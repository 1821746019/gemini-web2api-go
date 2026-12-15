package app

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
	"unicode"
)

func TestAnthropicToOpenAIConversion(t *testing.T) {
	raw := `{
		"model": "gemini-4-neon",
		"system": [{"type": "text", "text": "Be concise."}, {"type": "text", "text": "Use tools."}],
		"tools": [
			{"name": "read_file", "description": "Read a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}
		],
		"tool_choice": {"type": "tool", "name": "read_file"},
		"messages": [
			{"role": "user", "content": "Check a.go"},
			{"role": "assistant", "content": [
				{"type": "thinking", "thinking": "old private thought"},
				{"type": "text", "text": "Reading now."},
				{"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {"path": "a.go"}}
			]},
			{"role": "user", "content": [
				{"type": "tool_result", "tool_use_id": "toolu_01", "content": [{"type": "text", "text": "package main"}]},
				{"type": "text", "text": "Now summarize it."}
			]}
		]
	}`
	var req anthropicRequest
	if err := json.Unmarshal([]byte(raw), &req); err != nil {
		t.Fatalf("unmarshal failed: %v", err)
	}
	msgs, tools, choice, err := anthropicToOpenAI(&req)
	if err != nil {
		t.Fatalf("anthropicToOpenAI failed: %v", err)
	}
	if len(tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(tools))
	}
	choiceMap, _ := choice.(map[string]interface{})
	if choiceMap == nil || choiceMap["type"] != "function" {
		t.Fatalf("expected forced function tool_choice, got %#v", choice)
	}
	// system, user, assistant, tool, user
	if len(msgs) != 5 {
		t.Fatalf("expected 5 internal messages, got %d: %#v", len(msgs), msgs)
	}
	if getStr(msgs[0], "role") != "system" || !strings.Contains(getStr(msgs[0], "content"), "Be concise.\nUse tools.") {
		t.Fatalf("unexpected system msg: %#v", msgs[0])
	}
	if strings.Contains(getStr(msgs[2], "content"), "old private thought") {
		t.Fatalf("historical thinking block must not be replayed into prompt: %#v", msgs[2])
	}
	if getStr(msgs[3], "role") != "tool" || getStr(msgs[3], "name") != "read_file" || getStr(msgs[3], "tool_call_id") != "toolu_01" {
		t.Fatalf("tool_result did not recover tool name from prior tool_use: %#v", msgs[3])
	}
	if getStr(msgs[4], "role") != "user" || getStr(msgs[4], "content") != "Now summarize it." {
		t.Fatalf("trailing user text after tool_result lost: %#v", msgs[4])
	}
	prompt, _ := messagesToPrompt(msgs, tools, choice)
	if !strings.Contains(prompt, `<ToolOutput tool="read_file">package main</ToolOutput>`) {
		t.Fatalf("expected <ToolOutput> in rendered prompt, got %q", prompt)
	}
}

func TestAnthropicToolChoiceAndMediaValidation(t *testing.T) {
	for raw, want := range map[string]string{
		``:                  "auto",
		`{"type":"auto"}`:   "auto",
		`{"type":"any"}`:    "required",
		`{"type":"none"}`:   "none",
	} {
		got, err := anthropicToolChoiceToOpenAI(json.RawMessage(raw))
		if err != nil || got != want {
			t.Fatalf("tool_choice %s: got (%#v, %v), want %q", raw, got, err, want)
		}
	}
	if _, err := anthropicToolChoiceToOpenAI(json.RawMessage(`{"type":"tool"}`)); err == nil {
		t.Fatal("tool_choice type=tool without name must fail")
	}

	// base64 image & document text
	req := &anthropicRequest{
		Messages: []anthropicMessage{{
			Role: "user",
			Content: json.RawMessage(`[
				{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}},
				{"type":"document","source":{"type":"text","data":"doc body"}},
				{"type":"text","text":"describe"}
			]`),
		}},
	}
	msgs, _, _, err := anthropicToOpenAI(req)
	if err != nil || len(msgs) != 1 {
		t.Fatalf("expected valid multimodal message, got msgs=%#v err=%v", msgs, err)
	}
	parts, _ := msgs[0]["content"].([]interface{})
	if len(parts) != 2 {
		t.Fatalf("expected text + image_url parts, got %#v", parts)
	}
}

func TestAnthropicMessagesNonStreamAndMultiTurnToolReplay(t *testing.T) {
	resetConversationTestState(t)
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtMu.Unlock()

	var turns []int
	var prompts []string
	stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
		turns = append(turns, st.turn)
		prompts = append(prompts, prompt)
		st.cid = "c_anth_001"
		st.turn++
		if len(turns) == 1 {
			raw := conversationTestRaw(t, "Let me check.\n```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"main.go\"}}\n```")
			return &StreamResult{Raw: raw, Reasoning: "thinking step 1"}, nil
		}
		return &StreamResult{Raw: conversationTestRaw(t, "All looks good.")}, nil
	})

	doReq := func(payload map[string]interface{}) (int, map[string]interface{}) {
		t.Helper()
		b, _ := json.Marshal(payload)
		r := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(b))
		r.Header.Set("x-api-key", "test-caller")
		w := httptest.NewRecorder()
		handleAnthropicMessages(w, r)
		var out map[string]interface{}
		_ = json.Unmarshal(w.Body.Bytes(), &out)
		return w.Code, out
	}

	tools := []map[string]interface{}{
		{"name": "read_file", "description": "read", "input_schema": map[string]interface{}{"type": "object"}},
	}
	code, resp1 := doReq(map[string]interface{}{
		"model":      "gemini-3.5-flash-lite",
		"max_tokens": 1024,
		"system":     "anth-system",
		"tools":      tools,
		"messages": []map[string]interface{}{
			{"role": "user", "content": "Inspect main.go"},
		},
	})
	if code != 200 {
		t.Fatalf("turn 1 status=%d body=%#v", code, resp1)
	}
	if resp1["type"] != "message" || resp1["role"] != "assistant" || resp1["stop_reason"] != "tool_use" {
		t.Fatalf("unexpected turn 1 response: %#v", resp1)
	}
	blocks, _ := resp1["content"].([]interface{})
	if len(blocks) != 3 {
		t.Fatalf("expected thinking + text + tool_use blocks, got %#v", blocks)
	}
	b0 := blocks[0].(map[string]interface{})
	b1 := blocks[1].(map[string]interface{})
	b2 := blocks[2].(map[string]interface{})
	wantSig1 := anthropicThinkingSignature(sha256.Sum256([]byte("thinking step 1")))
	if b0["type"] != "thinking" || b0["thinking"] != "thinking step 1" || b0["signature"] != wantSig1 {
		t.Fatalf("unexpected thinking block: %#v (want sig=%q)", b0, wantSig1)
	}
	if b1["type"] != "text" || b1["text"] != "Let me check." {
		t.Fatalf("unexpected text block: %#v", b1)
	}
	toolID, _ := b2["id"].(string)
	inputObj, _ := b2["input"].(map[string]interface{})
	if b2["type"] != "tool_use" || b2["name"] != "read_file" || toolID == "" || inputObj["path"] != "main.go" {
		t.Fatalf("unexpected tool_use block: %#v", b2)
	}

	// Turn 2: replay assistant content + tool_result → must continue same upstream conversation (turn 1)
	code2, resp2 := doReq(map[string]interface{}{
		"model":      "gemini-3.5-flash-lite",
		"max_tokens": 1024,
		"system":     "anth-system",
		"tools":      tools,
		"messages": []map[string]interface{}{
			{"role": "user", "content": "Inspect main.go"},
			{"role": "assistant", "content": blocks},
			{"role": "user", "content": []map[string]interface{}{
				{"type": "tool_result", "tool_use_id": toolID, "content": "package main"},
			}},
		},
	})
	if code2 != 200 || resp2["stop_reason"] != "end_turn" {
		t.Fatalf("turn 2 status=%d body=%#v", code2, resp2)
	}
	if len(turns) != 2 || turns[0] != 0 || turns[1] != 1 {
		t.Fatalf("expected multi-turn continuation [0 1], got %v", turns)
	}
	if !strings.Contains(prompts[1], `<ToolOutput tool="read_file">package main</ToolOutput>`) {
		t.Fatalf("turn 2 delta should contain <ToolOutput>, got %q", prompts[1])
	}
}

func TestAnthropicMessagesStreamingSSEAndErrorMapping(t *testing.T) {
	resetConversationTestState(t)
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtMu.Unlock()

	oldRun := runConversationTurn
	t.Cleanup(func() { runConversationTurn = oldRun })
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		if onReasoning != nil {
			onReasoning("step A")
			onReasoning(" step B")
		}
		full := "Hello world.\n```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"x.go\"}}\n```"
		if onDelta != nil {
			for _, ch := range strings.Split(full, "") {
				onDelta(ch)
			}
		}
		conv.cid = "c_sse_1"
		conv.turn++
		return &StreamResult{
			Raw:              conversationTestRaw(t, full),
			Reasoning:        "step A step B",
			Emitted:          full,
			EmittedReasoning: "step A step B",
		}, nil
	}

	reqBody := `{
		"model": "gemini-3.5-flash-lite",
		"max_tokens": 1024,
		"stream": true,
		"tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
		"messages": [{"role": "user", "content": "hi"}]
	}`
	r := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(reqBody))
	w := httptest.NewRecorder()
	handleAnthropicMessages(w, r)

	if w.Code != 200 {
		t.Fatalf("expected 200 SSE, got %d: %s", w.Code, w.Body.String())
	}
	if !strings.HasPrefix(w.Header().Get("Content-Type"), "text/event-stream") {
		t.Fatalf("expected text/event-stream, got %q", w.Header().Get("Content-Type"))
	}
	body := w.Body.String()
	wantStreamSig := anthropicThinkingSignature(sha256.Sum256([]byte("step A step B")))
	for _, want := range []string{
		"event: message_start\n",
		`"content_block":{"signature":"","thinking":"","type":"thinking"}`,
		`"thinking":"step A"`,
		`"type":"thinking_delta"`,
		`"delta":{"signature":"` + wantStreamSig + `","type":"signature_delta"}`,
		`"type":"text"`,
		`"text":"H"`,
		`"type":"text_delta"`,
		`"type":"tool_use"`,
		`"partial_json":"{\"path\":\"x.go\"}"`,
		`"type":"input_json_delta"`,
		`"stop_reason":"tool_use"`,
		"event: message_stop\n",
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("SSE stream missing %q\n---\n%s", want, body)
		}
	}
	if strings.Contains(body, "```tool_call") {
		t.Fatalf("raw tool_call fence leaked into Anthropic SSE stream:\n%s", body)
	}

	// Pre-stream 429 ModelDowngradedError must return Anthropic error envelope + Retry-After header.
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		return &StreamResult{}, &ModelDowngradedError{Requested: "4 Neon", Reported: "4 Hydrogen", RetryAfter: 90 * time.Second}
	}
	r2 := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(reqBody))
	w2 := httptest.NewRecorder()
	handleAnthropicMessages(w2, r2)
	if w2.Code != 429 || w2.Header().Get("Retry-After") != "90" {
		t.Fatalf("expected 429 + Retry-After=90, got %d header=%q body=%s", w2.Code, w2.Header().Get("Retry-After"), w2.Body.String())
	}
	if !strings.Contains(w2.Body.String(), `"type":"rate_limit_error"`) {
		t.Fatalf("expected Anthropic rate_limit_error body, got %s", w2.Body.String())
	}

	// POST /v1/messages/count_tokens
	r3 := httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens", strings.NewReader(reqBody))
	w3 := httptest.NewRecorder()
	handleAnthropicCountTokens(w3, r3)
	if w3.Code != 200 {
		t.Fatalf("count_tokens status=%d body=%s", w3.Code, w3.Body.String())
	}
	var ct struct {
		InputTokens int `json:"input_tokens"`
	}
	if err := json.Unmarshal(w3.Body.Bytes(), &ct); err != nil || ct.InputTokens <= 0 {
		t.Fatalf("unexpected count_tokens response: %s", w3.Body.String())
	}
}

type repeatByteReader byte

func (b repeatByteReader) Read(p []byte) (int, error) {
	for i := range p {
		p[i] = byte(b)
	}
	return len(p), nil
}

func TestAnthropicReviewRegressions(t *testing.T) {
	// 1. >53-bit integer precision preserved in tool_use input and parseToolInputObject
	obj, compact := parseToolInputObject(`{"id":9007199254740993,"nested":[9007199254740995]}`)
	if compact != `{"id":9007199254740993,"nested":[9007199254740995]}` {
		t.Fatalf("large int precision lost: %s", compact)
	}
	if _, ok := obj["id"].(json.Number); !ok {
		t.Fatalf("expected json.Number, got %T", obj["id"])
	}
	// Trailing garbage after JSON object must fall back safely to {}
	if _, bad := parseToolInputObject(`{"a":1} trailing`); bad != "{}" {
		t.Fatalf("trailing garbage should fall back to {}, got %s", bad)
	}

	// 2. Document title sanitization (slashes/C0+C1 control chars/>255 bytes UTF-8) + uppercase document URL media_type
	pdfB64 := base64.StdEncoding.EncodeToString([]byte("%PDF-1.4\nhello"))
	longTitle := "dir/sub\\file\x00\u0085_" + strings.Repeat("中", 100) + ".pdf"
	req := &anthropicRequest{
		Messages: []anthropicMessage{{
			Role: "user",
			Content: json.RawMessage(`[` +
				`{"type":"document","title":` + strconvQuote(longTitle) + `,"source":{"type":"base64","media_type":"application/pdf","data":"` + pdfB64 + `"}},` +
				`{"type":"document","source":{"type":"url","media_type":"IMAGE/PNG; charset=utf-8","url":"https://example.com/a.png"}},` +
				`{"type":"tool_result","tool_use_id":"t1","is_error":true,"content":{"code":500,"msg":"boom"}}` +
				`]`),
		}},
	}
	msgs, _, _, err := anthropicToOpenAI(req)
	if err != nil {
		t.Fatalf("anthropicToOpenAI failed on sanitized document/url/raw tool_result: %v", err)
	}
	// msgs[0] = tool_result (raw JSON object with is_error prefix), msgs[1] = user with media parts
	if len(msgs) != 2 || getStr(msgs[0], "role") != "tool" || !strings.HasPrefix(getStr(msgs[0], "content"), "Error: {") {
		t.Fatalf("expected Error: prefix on raw JSON tool_result, got %#v", msgs)
	}
	parts, _ := msgs[1]["content"].([]interface{})
	if len(parts) != 2 {
		t.Fatalf("expected 2 media parts, got %#v", parts)
	}
	docPart, _ := parts[0].(map[string]interface{})
	fn, _ := docPart["filename"].(string)
	if fn == "" || len(fn) > 255 || strings.ContainsAny(fn, "/\\") || strings.ContainsFunc(fn, unicode.IsControl) {
		t.Fatalf("document filename not properly sanitized: %q (len=%d)", fn, len(fn))
	}
	// Non-ASCII whitespace wrapped in slashes/underscores must fall back to a valid non-blank filename
	if wsName := sanitizeDocumentFilename("/\u3000_\u00A0/", "application/pdf", 2); strings.TrimSpace(wsName) == "" || wsName != "2_attachment.pdf" {
		t.Fatalf("whitespace-only sanitized title must fall back, got %q", wsName)
	}
	// Must pass collectImages / materializeDocument validation without error
	if _, err := collectImages([]map[string]interface{}{
		{"role": "user", "content": []interface{}{docPart}},
	}, ""); err != nil {
		t.Fatalf("sanitized document rejected by collectImages: %v", err)
	}
	urlPart, _ := parts[1].(map[string]interface{})
	if urlPart["type"] != "image_url" {
		t.Fatalf("uppercase IMAGE/PNG document url should normalize to image_url, got %#v", urlPart)
	}

	// 3. applyAnthropicThinkingOption: default medium, adaptive+effort, budget_tokens, disabled, no-cookie guard
	mcNoCookie := ModelConfig{HexID: hexFlash36, Thinking: false, ThinkWire: 0}
	applyAnthropicThinkingOption(&mcNoCookie, json.RawMessage(`{"type":"adaptive"}`), nil)
	if mcNoCookie.thinkWire() != thinkingNormal {
		t.Fatalf("thinking must stay normal without cookie: %+v", mcNoCookie)
	}
	addTestAccount(t, "anth_think_acct")
	mcDefault := ModelConfig{HexID: hexNeon4}
	applyAnthropicThinkingOption(&mcDefault, nil, nil)
	if mcDefault.thinkWire() != thinkingMedium {
		t.Fatalf("omitted thinking must default to medium (4), got %+v", mcDefault)
	}
	mcAdaptive := ModelConfig{HexID: hexFlash36}
	applyAnthropicThinkingOption(&mcAdaptive, json.RawMessage(`{"type":"adaptive"}`), json.RawMessage(`{"effort":"high"}`))
	if mcAdaptive.thinkWire() != thinkingExtended || !mcAdaptive.Thinking {
		t.Fatalf("adaptive+high should select high (2), got %+v", mcAdaptive)
	}
	applyAnthropicThinkingOption(&mcAdaptive, json.RawMessage(`{"type":"enabled","budget_tokens":4096}`), nil)
	if mcAdaptive.thinkWire() != thinkingMedium {
		t.Fatalf("enabled+4096 should select medium (4), got %+v", mcAdaptive)
	}
	applyAnthropicThinkingOption(&mcAdaptive, json.RawMessage(`{"type":"disabled"}`), nil)
	if mcAdaptive.thinkWire() != thinkingNormal || mcAdaptive.Thinking {
		t.Fatalf("disabled should select normal/off (1), got %+v", mcAdaptive)
	}

	// 4. requireAnthropicAPIKey returns Anthropic 401 authentication_error envelope
	oldKey := getAPIKey()
	apiKeyRuntime.Store("sk-ant-test-secret-key-0123456789")
	t.Cleanup(func() { apiKeyRuntime.Store(oldKey) })
	protected := requireAnthropicAPIKey(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(200)
	})
	w401 := httptest.NewRecorder()
	protected(w401, httptest.NewRequest(http.MethodPost, "/v1/messages", nil))
	if w401.Code != 401 || !strings.Contains(w401.Body.String(), `"type":"authentication_error"`) {
		t.Fatalf("expected 401 Anthropic authentication_error, got %d %s", w401.Code, w401.Body.String())
	}
	w200 := httptest.NewRecorder()
	rOK := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	rOK.Header.Set("x-api-key", "sk-ant-test-secret-key-0123456789")
	protected(w200, rOK)
	if w200.Code != 200 {
		t.Fatalf("valid x-api-key rejected with %d", w200.Code)
	}

	// 5. Oversized request body returns 413 request_too_large
	w413 := httptest.NewRecorder()
	rBig := httptest.NewRequest(http.MethodPost, "/v1/messages", io.LimitReader(repeatByteReader(' '), int64(maxRequestBodyBytes)+1))
	handleAnthropicMessages(w413, rBig)
	if w413.Code != http.StatusRequestEntityTooLarge || !strings.Contains(w413.Body.String(), `"type":"request_too_large"`) {
		t.Fatalf("expected 413 request_too_large, got %d %s", w413.Code, w413.Body.String())
	}
}

func strconvQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

func TestAnthropicSSENeverInterleavesThinkingAfterTextAndDedupReasoning(t *testing.T) {
	// 1. cleanGeminiReasoning & rtracker collapse Gemini 4 Neon's repeated "\n\n\n\n<Title>" frames
	rt := &deltaTracker{reasoning: true}
	if d := rt.Push("Assessing stress test results"); d != "Assessing stress test results" {
		t.Fatalf("frame 1 reasoning delta = %q", d)
	}
	if d := rt.Push("Assessing stress test results\n\n\n\nAssessing stress test results"); d != "" {
		t.Fatalf("duplicate reasoning paragraph must not re-emit, got %q", d)
	}
	if d := rt.Push("Assessing stress test results\n\n\n\nAssessing stress test results\n\n\n\nDrafting report"); d != "\n\nDrafting report" {
		t.Fatalf("distinct reasoning paragraph delta = %q", d)
	}

	// 2. anthropicSSEWriter ignores late SendThinking once SendText has started,
	//    keeping Markdown tokens like `d0ba24a` intact inside a single text block.
	w := httptest.NewRecorder()
	asw := newAnthropicSSEWriter(w, "msg_noint", "gemini-4-neon-thinking", 10)
	asw.SendThinking("Assessing stress test results")
	asw.SendText("本轮重点针对 `d0ba2")
	asw.SendThinking("\n\n\n\nAssessing stress test results")
	asw.SendThinking("Late thought after text")
	asw.SendText("4a` 之后的边界条件")
	asw.Finish("end_turn", 12)

	body := w.Body.String()
	if got := strings.Count(body, `"type":"content_block_start"`); got != 2 {
		t.Fatalf("expected exactly 2 content blocks (1 thinking + 1 text), got %d:\n%s", got, body)
	}
	if strings.Contains(body, "Late thought after text") {
		t.Fatalf("late thinking after text start must not interleave into SSE stream:\n%s", body)
	}
}

func TestDeltaTrackerIncrementalDuplicateReasoningParagraph(t *testing.T) {
	// 1. 增量分帧到达的重复思考段：半截重复前缀先扣住，补全折叠后不失配，后续新段正常续发
	rt := &deltaTracker{reasoning: true}
	if d := rt.Push("Assessing stress test results"); d != "Assessing stress test results" {
		t.Fatalf("frame 1 = %q", d)
	}
	if d := rt.Push("Assessing stress test results\n\n\n\nAssessing"); d != "" {
		t.Fatalf("partial duplicate prefix must be held back, got %q", d)
	}
	if d := rt.Push("Assessing stress test results\n\n\n\nAssessing stress"); d != "" {
		t.Fatalf("longer partial duplicate prefix must be held back, got %q", d)
	}
	if d := rt.Push("Assessing stress test results\n\n\n\nAssessing stress test results"); d != "" {
		t.Fatalf("completed duplicate paragraph must collapse cleanly, got %q", d)
	}
	if d := rt.Push("Assessing stress test results\n\n\n\nAssessing stress test results\n\n\n\nDrafting report"); d != "\n\nDrafting report" {
		t.Fatalf("new paragraph after collapsed duplicate must stream cleanly without diverging, got %q (diverged=%v)", d, rt.diverged)
	}
	if rt.diverged {
		t.Fatal("reasoning deltaTracker must not diverge on incremental duplicate paragraph")
	}

	// 2. 开头碰巧重合但随后分化成新段落：前半截暂扣，一分化立刻整段发出
	rt2 := &deltaTracker{reasoning: true}
	if d := rt2.Push("Assessing stress test results"); d != "Assessing stress test results" {
		t.Fatalf("rt2 frame 1 = %q", d)
	}
	if d := rt2.Push("Assessing stress test results\n\nAssessing"); d != "" {
		t.Fatalf("rt2 ambiguous prefix should hold, got %q", d)
	}
	if d := rt2.Push("Assessing stress test results\n\nAssessing new edge cases"); d != "\n\nAssessing new edge cases" {
		t.Fatalf("rt2 diverged paragraph should flush immediately, got %q", d)
	}

	// 3. 若整条思考确实以较短前缀段落收尾，流结束时由 remainingOf 补发
	rt3 := &deltaTracker{reasoning: true}
	rawFinal := "Alpha beta\n\nAlpha"
	if d := rt3.Push(rawFinal); d != "Alpha beta" {
		t.Fatalf("rt3 streaming frame = %q", d)
	}
	if rem := remainingOf(cleanGeminiReasoning(rawFinal), rt3.emitted); rem != "\n\nAlpha" {
		t.Fatalf("remainingOf must flush trailing prefix paragraph at EOF, got %q", rem)
	}
}
