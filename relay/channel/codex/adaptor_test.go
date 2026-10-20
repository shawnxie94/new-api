package codex

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/QuantumNous/new-api/constant"
	"github.com/QuantumNous/new-api/relay/channel"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	relayconstant "github.com/QuantumNous/new-api/relay/constant"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
	"github.com/samber/lo"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGetRequestURLAlphaSearch(t *testing.T) {
	adaptor := &Adaptor{}
	info := &relaycommon.RelayInfo{
		ChannelMeta: &relaycommon.ChannelMeta{
			ChannelType:    constant.ChannelTypeCodex,
			ChannelBaseUrl: "https://chatgpt.com",
		},
		RelayMode: relayconstant.RelayModeAlphaSearch,
	}

	url, err := adaptor.GetRequestURL(info)
	require.NoError(t, err)
	assert.Equal(t, "https://chatgpt.com/backend-api/codex/alpha/search", url)
}

// The Codex backend rejects these fields, so the adaptor clears them rather
// than forwarding what the client sent.
func TestConvertOpenAIResponsesRequestDropsPenalties(t *testing.T) {
	adaptor := &Adaptor{}
	info := &relaycommon.RelayInfo{
		ChannelMeta: &relaycommon.ChannelMeta{ChannelType: constant.ChannelTypeCodex},
		RelayMode:   relayconstant.RelayModeResponses,
	}

	converted, err := adaptor.ConvertOpenAIResponsesRequest(nil, info, dto.OpenAIResponsesRequest{
		Model:            "gpt-5-codex",
		Input:            json.RawMessage(`"hello"`),
		MaxOutputTokens:  lo.ToPtr(uint(128)),
		Temperature:      lo.ToPtr(1.0),
		FrequencyPenalty: json.RawMessage(`1.5`),
		PresencePenalty:  json.RawMessage(`1.5`),
	})
	require.NoError(t, err)

	request, ok := converted.(dto.OpenAIResponsesRequest)
	require.True(t, ok)
	assert.Nil(t, request.MaxOutputTokens)
	assert.Nil(t, request.Temperature)
	assert.Nil(t, request.FrequencyPenalty)
	assert.Nil(t, request.PresencePenalty)
}

func TestConvertOpenAIResponsesRequestDeclaresHistoricalWebSearch(t *testing.T) {
	adaptor := &Adaptor{}
	info := &relaycommon.RelayInfo{
		ChannelMeta: &relaycommon.ChannelMeta{ChannelType: constant.ChannelTypeCodex},
		RelayMode:   relayconstant.RelayModeResponses,
	}
	input := json.RawMessage(`[{"type":"web_search_call","status":"completed","action":{"type":"search","query":"redacted"}}]`)

	converted, err := adaptor.ConvertOpenAIResponsesRequest(nil, info, dto.OpenAIResponsesRequest{
		Model: "gpt-5-codex",
		Input: input,
	})
	require.NoError(t, err)
	request, ok := converted.(dto.OpenAIResponsesRequest)
	require.True(t, ok)

	assert.JSONEq(t, string(input), string(request.Input))
	assert.JSONEq(t, `[{"type":"web_search","external_web_access":false}]`, string(request.Tools))
	assert.JSONEq(t, `"none"`, string(request.ToolChoice))
}

func TestConvertOpenAIResponsesRequestKeepsExistingToolsForWebSearchHistory(t *testing.T) {
	adaptor := &Adaptor{}
	info := &relaycommon.RelayInfo{
		ChannelMeta: &relaycommon.ChannelMeta{ChannelType: constant.ChannelTypeCodex},
		RelayMode:   relayconstant.RelayModeResponses,
	}

	converted, err := adaptor.ConvertOpenAIResponsesRequest(nil, info, dto.OpenAIResponsesRequest{
		Input:      json.RawMessage(`[{"type":"web_search_call"}]`),
		Tools:      json.RawMessage(`[{"type":"function","name":"lookup","parameters":{"type":"object"}}]`),
		ToolChoice: json.RawMessage(`"auto"`),
	})
	require.NoError(t, err)
	request, ok := converted.(dto.OpenAIResponsesRequest)
	require.True(t, ok)

	assert.JSONEq(t, `[{"type":"function","name":"lookup","parameters":{"type":"object"}},{"type":"web_search","external_web_access":false}]`, string(request.Tools))
	assert.JSONEq(t, `"auto"`, string(request.ToolChoice))
}

func TestConvertOpenAIResponsesRequestDoesNotDuplicateWebSearchTool(t *testing.T) {
	adaptor := &Adaptor{}
	info := &relaycommon.RelayInfo{
		ChannelMeta: &relaycommon.ChannelMeta{ChannelType: constant.ChannelTypeCodex},
		RelayMode:   relayconstant.RelayModeResponses,
	}
	tools := json.RawMessage(`[{"type":"web_search_preview"}]`)

	converted, err := adaptor.ConvertOpenAIResponsesRequest(nil, info, dto.OpenAIResponsesRequest{
		Input:      json.RawMessage(`[{"type":"web_search_call"}]`),
		Tools:      tools,
		ToolChoice: json.RawMessage(`"auto"`),
	})
	require.NoError(t, err)
	request, ok := converted.(dto.OpenAIResponsesRequest)
	require.True(t, ok)

	assert.JSONEq(t, string(tools), string(request.Tools))
	assert.JSONEq(t, `"auto"`, string(request.ToolChoice))
}

func TestConvertOpenAIResponsesCompactRequestDoesNotInjectWebSearch(t *testing.T) {
	adaptor := &Adaptor{}
	info := &relaycommon.RelayInfo{
		ChannelMeta: &relaycommon.ChannelMeta{ChannelType: constant.ChannelTypeCodex},
		RelayMode:   relayconstant.RelayModeResponsesCompact,
	}

	converted, err := adaptor.ConvertOpenAIResponsesRequest(nil, info, dto.OpenAIResponsesRequest{
		Input: json.RawMessage(`[{"type":"web_search_call"}]`),
	})
	require.NoError(t, err)
	request, ok := converted.(dto.OpenAIResponsesRequest)
	require.True(t, ok)

	assert.Empty(t, request.Tools)
	assert.Empty(t, request.ToolChoice)
}

func affinityTestInfo() *relaycommon.RelayInfo {
	return &relaycommon.RelayInfo{
		UserId: 1, TokenId: 2, TokenKey: "fixture-only-client-key",
		ChannelMeta: &relaycommon.ChannelMeta{
			ChannelId: 3, ChannelType: constant.ChannelTypeCodex,
			ApiKey:          `{"access_token":"fixture-upstream-token","account_id":"fixture-account"}`,
			HeadersOverride: map[string]any{"session_id": "{client_header:session_id}"},
		},
		RelayMode: relayconstant.RelayModeResponses,
	}
}

func affinityTestRequest() dto.OpenAIResponsesRequest {
	return dto.OpenAIResponsesRequest{
		Model: "gpt-test", Instructions: json.RawMessage(`"private-system-prefix"`),
		Tools: json.RawMessage(`[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]`),
		Input: json.RawMessage(`[{"role":"user","content":[{"type":"input_text","text":"private-first-question"}]}]`),
	}
}

// Exercise conversion and the same header-override ordering as DoApiRequest.
func affinityTestHeader(t *testing.T, info *relaycommon.RelayInfo, request dto.OpenAIResponsesRequest, session string) string {
	t.Helper()
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	if session != "" {
		c.Request.Header.Set("session_id", session)
	}
	adaptor := &Adaptor{}
	converted, err := adaptor.ConvertOpenAIResponsesRequest(c, info, request)
	require.NoError(t, err)
	out, ok := converted.(dto.OpenAIResponsesRequest)
	require.True(t, ok)
	assert.Equal(t, request.Input, out.Input)
	assert.Equal(t, request.PromptCacheKey, out.PromptCacheKey)
	assert.Equal(t, request.Model, out.Model)
	headers := make(http.Header)
	require.NoError(t, adaptor.SetupRequestHeader(c, &headers, info))
	overrides, err := channel.ResolveHeaderOverride(info, c)
	require.NoError(t, err)
	for name, value := range overrides {
		headers.Set(name, value)
	}
	assert.Equal(t, session, c.GetHeader("session_id"), "affinity must not mutate incoming headers")
	assert.Equal(t, "Bearer fixture-upstream-token", headers.Get("Authorization"))
	return headers.Get("session_id")
}

func TestCodexCacheAffinityStablePrefixAndIsolation(t *testing.T) {
	base := affinityTestRequest()
	id := affinityTestHeader(t, affinityTestInfo(), base, "")
	require.NotEmpty(t, id)
	_, err := uuid.Parse(id)
	require.NoError(t, err)
	assert.NotContains(t, id, "private-")
	assert.NotContains(t, id, "fixture-only-client-key")

	for _, tc := range []struct {
		name   string
		change func(*relaycommon.RelayInfo, *dto.OpenAIResponsesRequest)
		same   bool
	}{
		{"later turns and tool results", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) {
			r.Input = json.RawMessage(`[{"role":"user","content":[{"type":"input_text","text":"private-first-question"}]},{"type":"function_call","call_id":"call-1","name":"lookup","arguments":"{}"},{"type":"function_call_output","call_id":"call-1","output":"done"},{"role":"user","content":"next question"}]`)
		}, true},
		{"JSON key order and whitespace", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) {
			r.Tools = json.RawMessage(`[ {"parameters":{"properties":{"city":{"type":"string"}},"type":"object"},"name":"lookup","type":"function"} ]`)
			r.Input = json.RawMessage(`[{"content":[{"text":"private-first-question","type":"input_text"}],"role":"user","type":"message","id":"ignored-message-id"}]`)
		}, true},
		{"string input", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) {
			r.Input = json.RawMessage(`"private-first-question"`)
		}, true},
		{"string message content", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) {
			r.Input = json.RawMessage(`[{"role":"user","content":"private-first-question"}]`)
		}, true},
		{"stream flag", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) { r.Stream = lo.ToPtr(true) }, true},
		{"request ID", func(i *relaycommon.RelayInfo, _ *dto.OpenAIResponsesRequest) { i.RequestId = "different-request" }, true},
		{"token", func(i *relaycommon.RelayInfo, _ *dto.OpenAIResponsesRequest) { i.TokenId++ }, false},
		{"user", func(i *relaycommon.RelayInfo, _ *dto.OpenAIResponsesRequest) { i.UserId++ }, false},
		{"channel", func(i *relaycommon.RelayInfo, _ *dto.OpenAIResponsesRequest) { i.ChannelId++ }, false},
		{"rotated client key", func(i *relaycommon.RelayInfo, _ *dto.OpenAIResponsesRequest) {
			i.TokenKey = "rotated-fixture-client-key"
		}, false},
		{"model", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) { r.Model = "another-model" }, false},
		{"first question", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) {
			r.Input = json.RawMessage(`"different first question"`)
		}, false},
		{"instructions", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) {
			r.Instructions = json.RawMessage(`"different instructions"`)
		}, false},
		{"tools", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) {
			r.Tools = json.RawMessage(`[{"type":"function","name":"another_tool"}]`)
		}, false},
		{"input system prefix", func(_ *relaycommon.RelayInfo, r *dto.OpenAIResponsesRequest) {
			r.Input = json.RawMessage(`[{"role":"system","content":"extra instructions"},{"role":"user","content":"private-first-question"}]`)
		}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			info, request := affinityTestInfo(), base
			tc.change(info, &request)
			got := affinityTestHeader(t, info, request, "")
			require.NotEmpty(t, got)
			if tc.same {
				assert.Equal(t, id, got)
			} else {
				assert.NotEqual(t, id, got)
			}
		})
	}
}

func TestCodexCacheAffinityPrioritiesAndOverrides(t *testing.T) {
	base := affinityTestRequest()
	prefixID := affinityTestHeader(t, affinityTestInfo(), base, "")
	base.PromptCacheKey = json.RawMessage(`"stable-client-cache-key"`)
	keyID := affinityTestHeader(t, affinityTestInfo(), base, "")
	require.NotEmpty(t, keyID)
	assert.NotEqual(t, prefixID, keyID)
	base.Input = json.RawMessage(`"completely different input"`)
	base.Instructions = json.RawMessage(`"different instructions"`)
	assert.Equal(t, keyID, affinityTestHeader(t, affinityTestInfo(), base, ""))
	base.PromptCacheKey = json.RawMessage(`"another cache key"`)
	assert.NotEqual(t, keyID, affinityTestHeader(t, affinityTestInfo(), base, ""))
	assert.Equal(t, "explicit-client-session", affinityTestHeader(t, affinityTestInfo(), base, "explicit-client-session"))

	info := affinityTestInfo()
	info.HeadersOverride = map[string]any{"session_id": "operator-override"}
	assert.Equal(t, "operator-override", affinityTestHeader(t, info, base, "explicit-client-session"))
	for _, raw := range []string{`null`, `""`, `"  "`} {
		r := affinityTestRequest()
		r.PromptCacheKey = json.RawMessage(raw)
		assert.Equal(t, prefixID, affinityTestHeader(t, affinityTestInfo(), r, ""))
	}
}

func TestCodexCacheAffinityMissingAnchorsAndRetry(t *testing.T) {
	for _, input := range []string{`null`, `[]`, `""`, `[{"type":"function_call_output","call_id":"c1","output":"done"}]`} {
		r := affinityTestRequest()
		r.Input = json.RawMessage(input)
		assert.Empty(t, affinityTestHeader(t, affinityTestInfo(), r, ""), "no global fallback for input %s", input)
	}
	info := affinityTestInfo()
	info.TokenKey = ""
	assert.Empty(t, affinityTestHeader(t, info, affinityTestRequest(), ""))

	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	adaptor := &Adaptor{}
	info = affinityTestInfo()
	_, err := adaptor.ConvertOpenAIResponsesRequest(c, info, affinityTestRequest())
	require.NoError(t, err)
	h := make(http.Header)
	require.NoError(t, adaptor.SetupRequestHeader(c, &h, info))
	require.NotEmpty(t, h.Get("session_id"))
	_, err = adaptor.ConvertOpenAIResponsesRequest(c, info, dto.OpenAIResponsesRequest{Model: "another-model", Input: json.RawMessage(`[]`)})
	require.NoError(t, err)
	h = make(http.Header)
	require.NoError(t, adaptor.SetupRequestHeader(c, &h, info))
	assert.Empty(t, h.Get("session_id"), "retry must clear stale affinity")

	first := affinityTestRequest()
	first.Tools = nil
	next := first
	next.Input = json.RawMessage(strings.TrimSuffix(string(first.Input), "]") + `,{"type":"web_search_call","status":"completed"}]`)
	assert.Equal(t, affinityTestHeader(t, affinityTestInfo(), first, ""), affinityTestHeader(t, affinityTestInfo(), next, ""), "synthetic history compatibility tool must not change caller prefix identity")
}
