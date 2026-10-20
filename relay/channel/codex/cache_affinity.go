package codex

import (
	"encoding/json"
	"strings"

	"github.com/QuantumNous/new-api/common"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/google/uuid"
)

const cacheAffinityContextKey = "codex:cache-affinity-id"

// This is an upstream routing hint, not an authentication or conversation token.
// HMAC keeps the caller's key and prefix private and is stable across restarts;
// key rotation intentionally starts a new affinity namespace.
func codexCacheAffinity(info *relaycommon.RelayInfo, request dto.OpenAIResponsesRequest) string {
	if info == nil || info.ChannelMeta == nil || info.UserId <= 0 || info.TokenId <= 0 || info.TokenKey == "" {
		return ""
	}
	seed := struct {
		Version   int    `json:"version"`
		UserID    int    `json:"user_id"`
		TokenID   int    `json:"token_id"`
		ChannelID int    `json:"channel_id"`
		Model     string `json:"model"`
		CacheKey  string `json:"cache_key,omitempty"`
		Prefix    []any  `json:"prefix,omitempty"`
	}{Version: 1, UserID: info.UserId, TokenID: info.TokenId, ChannelID: info.ChannelId, Model: request.Model}

	if len(request.PromptCacheKey) > 0 {
		// Preserve the body verbatim; invalid or empty keys simply cannot identify
		// a stable cache cohort. Normal upstream validation remains unchanged.
		_ = common.Unmarshal(request.PromptCacheKey, &seed.CacheKey)
	}
	if strings.TrimSpace(seed.CacheKey) == "" {
		seed.CacheKey = ""
		seed.Prefix = cacheAffinityPrefix(request)
		if len(seed.Prefix) == 0 {
			return ""
		}
	}
	encoded, err := common.Marshal(seed)
	if err != nil {
		return ""
	}
	// A UUID-shaped opaque hint also works with upstreams expecting UUID syntax.
	mac := common.GenerateHMACWithKey([]byte(info.TokenKey), string(encoded))
	return uuid.NewSHA1(uuid.NameSpaceOID, []byte(mac)).String()
}

// Only the stable prefix is hashed, never the whole conversation or latest turn.
// With no visible first-user anchor (for example compacted/tool-only input), do
// not collapse every request sharing system instructions into a global cohort.
func cacheAffinityPrefix(request dto.OpenAIResponsesRequest) []any {
	var instructions, tools any
	if len(request.Instructions) > 0 && common.Unmarshal(request.Instructions, &instructions) != nil {
		return nil
	}
	if len(request.Tools) > 0 && common.Unmarshal(request.Tools, &tools) != nil {
		return nil
	}
	if items, ok := tools.([]any); ok && len(items) == 0 {
		tools = nil
	}

	var firstUser any
	var systemPrefix []any
	if common.GetJsonType(request.Input) == "string" {
		var text string
		if common.Unmarshal(request.Input, &text) != nil {
			return nil
		}
		firstUser = affinityContent(text)
	} else {
		var input []struct {
			Type    string          `json:"type"`
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		}
		if common.Unmarshal(request.Input, &input) != nil {
			return nil
		}
		for _, item := range input {
			if item.Type != "" && item.Type != "message" {
				continue
			}
			if item.Role != "system" && item.Role != "developer" && item.Role != "user" {
				continue
			}
			var content any
			if common.Unmarshal(item.Content, &content) != nil {
				return nil
			}
			content = affinityContent(content)
			if item.Role == "user" {
				firstUser = content
				break
			}
			systemPrefix = append(systemPrefix, []any{item.Role, content})
		}
	}
	if firstUser == nil {
		return nil
	}
	return []any{instructions, tools, systemPrefix, firstUser}
}

// Native string input and equivalent converted Chat text share one cohort.
func affinityContent(content any) any {
	switch value := content.(type) {
	case string:
		if strings.TrimSpace(value) == "" {
			return nil
		}
		return []any{map[string]any{"type": "input_text", "text": value}}
	case []any:
		if len(value) > 0 {
			return value
		}
	}
	return nil
}
