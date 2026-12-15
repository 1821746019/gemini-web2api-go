package app

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func conversationTestCall(id, name, arguments string) map[string]interface{} {
	return map[string]interface{}{"id": id, "type": "function", "function": map[string]interface{}{"name": name, "arguments": arguments}}
}

func TestCanonicalMessagesTracksToolIdentity(t *testing.T) {
	base := []map[string]interface{}{{"role": "assistant", "content": "", "tool_calls": []interface{}{conversationTestCall("call_1", "read_file", `{"path":"one"}`)}}}
	for _, tc := range []struct{ label, id, name, args string }{
		{"id", "call_2", "read_file", `{"path":"one"}`},
		{"name", "call_1", "write_file", `{"path":"one"}`},
		{"arguments", "call_1", "read_file", `{"path":"two"}`},
	} {
		t.Run(tc.label, func(t *testing.T) {
			changed := []map[string]interface{}{{"role": "assistant", "content": "", "tool_calls": []interface{}{conversationTestCall(tc.id, tc.name, tc.args)}}}
			if canonicalMessages(base) == canonicalMessages(changed) {
				t.Fatal("different tool call histories must not share a conversation")
			}
		})
	}
}

func TestCanonicalMessagesTracksToolResultAssociation(t *testing.T) {
	base := []map[string]interface{}{{"role": "tool", "content": "same result", "name": "read_file", "tool_call_id": "call_1"}}
	for _, tc := range []struct{ name, id string }{{"write_file", "call_1"}, {"read_file", "call_2"}} {
		changed := []map[string]interface{}{{"role": "tool", "content": "same result", "name": tc.name, "tool_call_id": tc.id}}
		if canonicalMessages(base) == canonicalMessages(changed) {
			t.Fatal("different tool result associations must not share a conversation")
		}
	}
}

func TestCanonicalMessagesDoesNotConfuseMessageBoundaries(t *testing.T) {
	one := []map[string]interface{}{{"role": "user", "content": "first\x1eassistant\x1fsecond"}}
	two := []map[string]interface{}{{"role": "user", "content": "first"}, {"role": "assistant", "content": "second"}}
	if canonicalMessages(one) == canonicalMessages(two) {
		t.Fatal("message text containing separators must not collide with another history")
	}
}

func TestCanonicalMessagesNormalizesOnlyToolArguments(t *testing.T) {
	first := []map[string]interface{}{{"role": "assistant", "content": "keep whitespace ", "tool_calls": []interface{}{conversationTestCall("call_1", "read_file", `{"path":"one","options":{"a":1,"b":2}}`)}}}
	equivalent := []map[string]interface{}{{"role": "assistant", "content": "keep whitespace ", "tool_calls": []interface{}{conversationTestCall("call_1", "read_file", ` { "options": {"b":2, "a":1}, "path": "one" } `)}}}
	if canonicalMessages(first) != canonicalMessages(equivalent) {
		t.Fatal("JSON argument formatting must not cause a false history miss")
	}
	equivalent[0]["content"] = "keep whitespace"
	if canonicalMessages(first) == canonicalMessages(equivalent) {
		t.Fatal("ordinary text whitespace must remain part of the exact history")
	}
	big := []map[string]interface{}{{"role": "assistant", "tool_calls": []interface{}{conversationTestCall("c", "n", `{"n":9007199254740992}`)}}}
	bigger := []map[string]interface{}{{"role": "assistant", "tool_calls": []interface{}{conversationTestCall("c", "n", `{"n":9007199254740993}`)}}}
	if canonicalMessages(big) == canonicalMessages(bigger) {
		t.Fatal("argument canonicalization must preserve integer precision")
	}
}

func TestCanonicalMessagesCoalescesAssistantReplay(t *testing.T) {
	call := conversationTestCall("call_1", "read_file", `{"path":"one"}`)
	combined := []map[string]interface{}{{"role": "assistant", "content": "Checking", "tool_calls": []interface{}{call}}}
	for _, split := range [][]map[string]interface{}{
		{{"role": "assistant", "tool_calls": []interface{}{call}}, {"role": "assistant", "content": "Checking"}},
		{{"role": "assistant", "content": "Checking"}, {"role": "assistant", "tool_calls": []interface{}{call}}},
	} {
		if canonicalMessages(combined) != canonicalMessages(split) {
			t.Fatal("separate assistant text and function call items must identify the same turn")
		}
	}
}

func resetConversationTestState(t *testing.T) {
	t.Helper()
	convMu.Lock()
	oldStore := convStore
	oldInFlight := convInFlight
	convStore = map[string]*convState{}
	convInFlight = map[string]*convFlight{}
	convMu.Unlock()
	if dbw != nil {
		_, _ = dbw.Exec(`DELETE FROM conversations`)
	}
	oldRT := rtCfg()
	rtMu.Lock()
	rtVal.AnonFirst = true
	rtVal.StrictModel = false
	rtMu.Unlock()
	t.Cleanup(func() {
		convMu.Lock()
		convStore = oldStore
		convInFlight = oldInFlight
		convMu.Unlock()
		rtMu.Lock()
		rtVal = oldRT
		rtMu.Unlock()
	})
}

func conversationTestRaw(t *testing.T, text string) string {
	t.Helper()
	inner := make([]interface{}, 44)
	inner[1] = []interface{}{"c_test", "r_test"}
	inner[4] = []interface{}{[]interface{}{"rc_test", []interface{}{text}, nil, nil, nil, nil, nil, nil, []interface{}{2}, "en"}}
	inner[39], inner[42], inner[43] = "cf41b0e0dd7d53e5", "3.5 Flash-Lite", true
	body, err := json.Marshal(inner)
	if err != nil {
		t.Fatal(err)
	}
	line, err := json.Marshal([]interface{}{[]interface{}{"wrb.fr", nil, string(body)}})
	if err != nil {
		t.Fatal(err)
	}
	return string(line)
}

func stubConversationTestTurn(t *testing.T, f func(string, ModelConfig, *convState) (*StreamResult, error)) {
	t.Helper()
	old := runConversationTurn
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, _ []pendingUpload, _, _ func(string)) (*StreamResult, error) {
		return f(prompt, mc, conv)
	}
	t.Cleanup(func() { runConversationTurn = old })
}

func conversationTestTools() []map[string]interface{} {
	return []map[string]interface{}{{"type": "function", "function": map[string]interface{}{"name": "read_file", "parameters": map[string]interface{}{"type": "object"}}}}
}

func TestConversationScopeSeparatesToolsAndRequestsButSharesTextModelsAndThinking(t *testing.T) {
	mc := Models["gemini-4-neon"]
	tools := conversationTestTools()
	base := convScopeKey(mc, tools, "auto", "thread-one")
	otherModel := Models["gemini-4-hydrogen"]
	otherThinking := mc
	otherThinking.ThinkWire = thinkingExtended
	// 文本模型切换模型或思考档位共享同一历史前缀树（由 convTakeLocked 检测配置变更并强制走 KDNZr 分支）
	if got := convScopeKey(otherModel, tools, "auto", "thread-one"); got != base {
		t.Errorf("text model switch must share history scope so it can KDNZr-branch instead of replaying full history")
	}
	if got := convScopeKey(otherThinking, tools, "auto", "thread-one"); got != base {
		t.Errorf("thinking tier switch must share history scope so it can KDNZr-branch")
	}
	otherTools := conversationTestTools()
	otherTools[0]["function"].(map[string]interface{})["description"] = "changed schema"
	for label, key := range map[string]string{
		"media":   convScopeKey(Models["gemini-image"], tools, "auto", "thread-one"),
		"tools":   convScopeKey(mc, otherTools, "auto", "thread-one"),
		"choice":  convScopeKey(mc, tools, "required", "thread-one"),
		"request": convScopeKey(mc, tools, "auto", "thread-two"),
	} {
		if key == base {
			t.Errorf("%s must start a different conversation scope", label)
		}
	}
}

func TestConversationTakeSelectsLongestProperPrefixAndCopiesState(t *testing.T) {
	resetConversationTestState(t)
	keys := []string{"short", "long", "whole"}
	st := &convState{cid: "long-conversation", turn: 2, accountID: 9, proxyID: 4}
	convPut("short", &convState{cid: "short-conversation", turn: 1})
	convPut("long", st)
	convPut("whole", &convState{cid: "must-not-use-whole-request"})
	st.cid = "mutated-after-put"
	got, prefix := convTake(keys)
	if got == nil || prefix != 2 || got.cid != "long-conversation" || got.accountID != 9 || got.proxyID != 4 {
		t.Fatalf("longest prefix and original state must be used, got %+v prefix=%d", got, prefix)
	}
	convMu.Lock()
	_, stillPresent := convStore["long"]
	_, wholePresent := convStore["whole"]
	convMu.Unlock()
	if stillPresent || !wholePresent {
		t.Fatal("take must consume only the selected proper prefix")
	}
}

func TestConversationTakeRejectsExpiredState(t *testing.T) {
	resetConversationTestState(t)
	convMu.Lock()
	convStore["expired"] = &convState{cid: "old", updated: time.Now().Add(-convTTL - time.Second)}
	convMu.Unlock()
	if got, prefix := convTake([]string{"expired", "suffix"}); got != nil || prefix != 0 {
		t.Fatalf("expired state must cold-start, got %+v prefix=%d", got, prefix)
	}
	convMu.Lock()
	_, kept := convStore["expired"]
	convMu.Unlock()
	if kept {
		t.Fatal("expired entry should be removed")
	}
}

func TestConversationTakeHasOneConcurrentOwner(t *testing.T) {
	resetConversationTestState(t)
	convPut("head", &convState{cid: "one-conversation"})
	var wg sync.WaitGroup
	owners := make(chan bool, 20)
	for i := 0; i < cap(owners); i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, _ := convTake([]string{"head", "suffix"})
			owners <- got != nil
		}()
	}
	wg.Wait()
	close(owners)
	n := 0
	for owner := range owners {
		if owner {
			n++
		}
	}
	if n != 1 {
		t.Fatalf("one upstream conversation must have exactly one owner, got %d", n)
	}
}

func TestCallGeminiConvSendsAllNewToolAndUserMessages(t *testing.T) {
	resetConversationTestState(t)
	mc := Models["gemini-3.5-flash-lite"]
	tools := conversationTestTools()
	first := []map[string]interface{}{{"role": "system", "content": "stable-system"}, {"role": "user", "content": "original-question"}}
	var prompts []string
	var turns []int
	stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
		prompts = append(prompts, prompt)
		turns = append(turns, st.turn)
		if len(prompts) == 1 {
			st.accountID, st.proxyID = 17, 4
		} else if st.accountID != 17 || st.proxyID != 4 || st.cid != "same-conversation" {
			t.Fatalf("continuation must retain account, proxy and upstream id: %+v", st)
		}
		st.cid = "same-conversation"
		st.turn++
		text := "finished"
		if len(prompts) == 1 {
			text = "Checking\n```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"one\"}}\n```\n```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"two\"}}\n```"
		}
		return &StreamResult{Raw: conversationTestRaw(t, text)}, nil
	})
	text, calls, _, err := callGeminiConv(first, mc, tools, "auto", nil, nil, conversationOptions{requestScope: "thread"})
	if err != nil || len(calls) != 2 {
		t.Fatalf("initial tool turn: %q %+v %v", text, calls, err)
	}
	callItems := make([]interface{}, len(calls))
	for i, c := range calls {
		callItems[i] = conversationTestCall(c.ID, c.Function.Name, c.Function.Arguments)
	}
	replay := append(append([]map[string]interface{}{}, first...),
		map[string]interface{}{"role": "assistant", "content": text, "tool_calls": callItems},
		map[string]interface{}{"role": "tool", "tool_call_id": calls[0].ID, "content": "result-one"},
		map[string]interface{}{"role": "tool", "tool_call_id": calls[1].ID, "content": "result-two"},
		map[string]interface{}{"role": "user", "content": "time-context-message"},
		map[string]interface{}{"role": "user", "content": "continue-now"})
	_, _, _, err = callGeminiConv(replay, mc, tools, "auto", nil, nil, conversationOptions{requestScope: "thread"})
	if err != nil {
		t.Fatal(err)
	}
	if len(turns) != 2 || turns[0] != 0 || turns[1] != 1 {
		t.Fatalf("expected same upstream conversation, turns=%v", turns)
	}
	for _, want := range []string{"result-one", "result-two", "time-context-message", "continue-now", `<ToolOutput tool="read_file">`} {
		if !strings.Contains(prompts[1], want) {
			t.Errorf("continuation dropped %q: %s", want, prompts[1])
		}
	}
	for _, old := range []string{"stable-system", "original-question", "Available tools"} {
		if strings.Contains(prompts[1], old) {
			t.Errorf("continuation resent old context %q", old)
		}
	}
}

func TestCallGeminiConvPlainChatAndConsumedHeads(t *testing.T) {
	resetConversationTestState(t)
	mc := Models["gemini-3.5-flash-lite"]
	first := []map[string]interface{}{{"role": "user", "content": "first-question"}}
	var turns []int
	stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
		turns = append(turns, st.turn)
		st.turn++
		return &StreamResult{Raw: conversationTestRaw(t, "first-answer")}, nil
	})
	if _, _, _, err := callGeminiConv(first, mc, nil, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	next := append(append([]map[string]interface{}{}, first...), map[string]interface{}{"role": "assistant", "content": "first-answer"}, map[string]interface{}{"role": "user", "content": "follow-up"})
	if _, _, _, err := callGeminiConv(next, mc, nil, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := callGeminiConv(next, mc, nil, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if len(turns) != 3 || turns[0] != 0 || turns[1] != 1 || turns[2] != 0 {
		t.Fatalf("ordinary follow-up should hit once, stale fork must cold-start: %v", turns)
	}
}

func TestCallGeminiConvChangedHistoryOrScopeStartsFresh(t *testing.T) {
	for _, change := range []string{"system", "model", "tools", "choice", "scope"} {
		t.Run(change, func(t *testing.T) {
			resetConversationTestState(t)
			mc := Models["gemini-3.5-flash-lite"]
			tools, choice, scope := conversationTestTools(), interface{}("auto"), "one"
			first := []map[string]interface{}{{"role": "system", "content": "stable"}, {"role": "user", "content": "question"}}
			var turns []int
			stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
				turns = append(turns, st.turn)
				st.turn++
				return &StreamResult{Raw: conversationTestRaw(t, "answer")}, nil
			})
			if _, _, _, err := callGeminiConv(first, mc, tools, choice, nil, nil, conversationOptions{requestScope: scope}); err != nil {
				t.Fatal(err)
			}
			next := []map[string]interface{}{{"role": "system", "content": "stable"}, {"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "next"}}
			switch change {
			case "system":
				next[0]["content"] = "changed"
			case "model":
				mc.Mode++
			case "tools":
				tools[0]["function"].(map[string]interface{})["description"] = "changed"
			case "choice":
				choice = "required"
			case "scope":
				scope = "two"
			}
			if _, _, _, err := callGeminiConv(next, mc, tools, choice, nil, nil, conversationOptions{requestScope: scope}); err != nil {
				t.Fatal(err)
			}
			if len(turns) != 2 || turns[1] != 0 {
				t.Fatalf("changed %s must cold-start: %v", change, turns)
			}
		})
	}
}

func TestCallGeminiConvFailedContinuationIsNotReused(t *testing.T) {
	resetConversationTestState(t)
	mc := Models["gemini-3.5-flash-lite"]
	first := []map[string]interface{}{{"role": "user", "content": "original-question"}}
	var turns []int
	stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
		turns = append(turns, st.turn)
		st.turn++ // Even a failed request may already have advanced upstream.
		if len(turns) == 2 {
			return &StreamResult{}, errors.New("lost upstream response")
		}
		return &StreamResult{Raw: conversationTestRaw(t, "answer")}, nil
	})
	if _, _, _, err := callGeminiConv(first, mc, nil, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	next := append(append([]map[string]interface{}{}, first...), map[string]interface{}{"role": "assistant", "content": "answer"}, map[string]interface{}{"role": "user", "content": "next"})
	if _, _, _, err := callGeminiConv(next, mc, nil, nil, nil, nil); err == nil {
		t.Fatal("expected upstream failure")
	}
	if _, _, _, err := callGeminiConv(next, mc, nil, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if len(turns) != 3 || turns[1] != 1 || turns[2] != 0 {
		t.Fatalf("failure must invalidate consumed head: %v", turns)
	}
}

func TestCallGeminiConvEmptyContinuationIsNotReused(t *testing.T) {
	resetConversationTestState(t)
	mc := Models["gemini-3.5-flash-lite"]
	first := []map[string]interface{}{{"role": "user", "content": "original-question"}}
	var turns []int
	stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
		turns = append(turns, st.turn)
		st.turn++
		if len(turns) == 2 {
			return &StreamResult{Raw: conversationTestRaw(t, "")}, nil
		}
		return &StreamResult{Raw: conversationTestRaw(t, "answer")}, nil
	})
	if _, _, _, err := callGeminiConv(first, mc, nil, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	next := append(append([]map[string]interface{}{}, first...), map[string]interface{}{"role": "assistant", "content": "answer"}, map[string]interface{}{"role": "user", "content": "next"})
	if _, _, _, err := callGeminiConv(next, mc, nil, nil, nil, nil); err == nil {
		t.Fatal("empty upstream result must fail")
	}
	if _, _, _, err := callGeminiConv(next, mc, nil, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if len(turns) != 3 || turns[1] != 1 || turns[2] != 0 {
		t.Fatalf("empty response must invalidate consumed head: %v", turns)
	}
}

func TestGeminiConversationFingerprintNormalizesOptionalWireIDs(t *testing.T) {
	original := []map[string]interface{}{
		{"role": "user", "content": "read one"},
		{"role": "assistant", "tool_calls": []interface{}{conversationTestCall("server_call", "read_file", `{"path":"one"}`)}},
		{"role": "tool", "tool_call_id": "server_call", "name": "read_file", "content": "result"},
	}
	replayed := []map[string]interface{}{
		{"role": "user", "content": "read one"},
		{"role": "assistant", "tool_calls": []interface{}{conversationTestCall("generated_on_replay", "read_file", `{"path":"one"}`)}},
		{"role": "tool", "name": "read_file", "content": "result"},
	}
	beforeOriginal, beforeReplay := canonicalMessages(original), canonicalMessages(replayed)
	first := convPrefixKeys(original, "gemini-thread", true)
	second := convPrefixKeys(replayed, "gemini-thread", true)
	if len(first) != 3 || len(second) != 3 || first[2] != second[2] {
		t.Fatalf("Gemini optional IDs must match the same logical call/result: %v vs %v", first, second)
	}
	strictFirst := convPrefixKeys(original, "openai-thread")
	strictSecond := convPrefixKeys(replayed, "openai-thread")
	if strictFirst[2] == strictSecond[2] {
		t.Fatal("OpenAI histories must retain explicit call IDs for matching")
	}
	if beforeOriginal != canonicalMessages(original) || beforeReplay != canonicalMessages(replayed) {
		t.Fatal("fingerprinting must not rewrite public call IDs or input messages")
	}
}

func TestGeminiConversationFingerprintKeepsExplicitResultAssociation(t *testing.T) {
	makeHistory := func(firstID, secondID string) []map[string]interface{} {
		return []map[string]interface{}{
			{"role": "assistant", "tool_calls": []interface{}{
				conversationTestCall("call_one", "read_file", `{"path":"one"}`),
				conversationTestCall("call_two", "read_file", `{"path":"two"}`),
			}},
			{"role": "tool", "tool_call_id": firstID, "name": "read_file", "content": "result-A"},
			{"role": "tool", "tool_call_id": secondID, "name": "read_file", "content": "result-B"},
		}
	}
	ordered := convPrefixKeys(makeHistory("call_one", "call_two"), "gemini-thread", true)
	swapped := convPrefixKeys(makeHistory("call_two", "call_one"), "gemini-thread", true)
	if ordered[len(ordered)-1] == swapped[len(swapped)-1] {
		t.Fatal("result text associated with a different explicit call must not hit")
	}
}

// 新会话挑到的号取不到 XSRF：换下一个号重来，不能直接把错误回给客户端（#106）。
func TestCallGeminiConvSwitchesAccountWhenXSRFFails(t *testing.T) {
	resetConversationTestState(t)
	rtMu.Lock()
	rtVal.AnonFirst = false
	rtMu.Unlock()
	dead := addTestAccount(t, "convDead")
	addTestAccount(t, "convAlive")
	mc := Models["gemini-3.5-flash-lite"]
	var tried []int64
	stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
		tried = append(tried, st.accountID)
		if st.accountID == dead {
			return &StreamResult{AccountID: dead}, &convAccountUnusableError{AccountID: dead, Err: errors.New("no SNlM0e in page")}
		}
		st.turn++
		return &StreamResult{Raw: conversationTestRaw(t, "ok"), AccountID: st.accountID}, nil
	})
	msgs := []map[string]interface{}{{"role": "user", "content": "hi"}}
	for i := 0; i < 3; i++ {
		text, _, _, err := callGeminiConv(msgs, mc, nil, nil, nil, nil)
		if err != nil || text != "ok" {
			t.Fatalf("第 %d 次应换到好号成功，得到 text=%q err=%v（试过 %v）", i, text, err, tried)
		}
	}
	seen := 0
	for i, id := range tried {
		if id == dead {
			seen++
			if i+1 >= len(tried) || tried[i+1] == dead {
				t.Fatalf("坏号失败后同一请求不该再挑它：%v", tried)
			}
		}
	}
	if seen == 0 {
		t.Skip("测试库里号太多，这几次没挑到坏号")
	}
}

// 号全坏：报取 XSRF 失败，不能说成模型降级。
func TestCallGeminiConvAllAccountsUnusable(t *testing.T) {
	resetConversationTestState(t)
	rtMu.Lock()
	rtVal.AnonFirst = false
	rtMu.Unlock()
	addTestAccount(t, "convDeadOnly")
	calls := 0
	stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
		calls++
		return &StreamResult{AccountID: st.accountID}, &convAccountUnusableError{AccountID: st.accountID, Err: errors.New("no SNlM0e in page")}
	})
	_, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "hi"}}, Models["gemini-3.5-flash-lite"], nil, nil, nil, nil)
	var unusable *convAccountUnusableError
	var mde *ModelDowngradedError
	if !errors.As(err, &unusable) || errors.As(err, &mde) {
		t.Fatalf("应报取 XSRF 失败，得到 %v", err)
	}
	if calls > maxCookieTries {
		t.Fatalf("最多试 %d 个号，实际 %d", maxCookieTries, calls)
	}
}

// 多轮路径里文本模型被切去生图：取回的图附在正文后面返回（#105）。
func TestCallGeminiConvAppendsUnrequestedMedia(t *testing.T) {
	resetConversationTestState(t)
	stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
		st.turn++
		return &StreamResult{Raw: conversationTestRaw(t, "Here is your image."), UpstreamModel: "Nano Banana 2.1",
			Artifacts: []MediaArtifact{{Mime: "image/png", Data: []byte("png")}}}, nil
	})
	text, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "draw a cat"}},
		Models["gemini-3.5-flash-lite"], nil, nil, nil, nil)
	if err != nil || !strings.Contains(text, "Here is your image.") || !strings.Contains(text, "![image](data:image/png;base64,cG5n)") {
		t.Fatalf("应返回正文加图片，得到 text=%q err=%v", text, err)
	}
}

func TestParseConvIDsCandidateInWrappedPayload(t *testing.T) {
	raw := conversationTestRaw(t, "example answer")
	cid, rid, rcid, _ := parseConvIDs(raw)
	if cid != "c_test" || rid != "r_test" || rcid != "rc_test" {
		t.Fatalf("got %q, %q, %q", cid, rid, rcid)
	}
}

func TestBuildPromptSkipsEmptyAssistantAndFramesUserAfterTool(t *testing.T) {
	msgs := []map[string]interface{}{
		{"role": "assistant", "content": ""},
		{"role": "tool", "name": "read_file", "content": "ok"},
		{"role": "user", "content": "steer now"},
	}
	got := buildPrompt(msgs, nil, nil)
	if strings.Contains(got, "[Assistant]:") {
		t.Fatalf("empty assistant turn should not emit bare [Assistant]: prefix: %q", got)
	}
	if !strings.Contains(got, "[User]: steer now") {
		t.Fatalf("user message following tool output should be framed with [User]:, got %q", got)
	}
	withTools := buildPrompt(append([]map[string]interface{}{{"role": "user", "content": "first"}}, msgs...), conversationTestTools(), "auto")
	if !strings.Contains(withTools, "[User]: steer now") {
		t.Fatalf("cold-start prompt with tools should also frame steer after tool output, got %q", withTools)
	}
}

func TestCallGeminiConvPreUpstreamAndCancelRecovery(t *testing.T) {
	t.Run("transient-pre-upstream-restores-head", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "pre-upstream")
		rtMu.Lock()
		rtVal.AnonFirst = false
		rtMu.Unlock()
		mc := Models["gemini-3.5-flash-lite"]
		var attempts int
		stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
			attempts++
			if attempts == 1 {
				st.cid, st.rid, st.rcid = "c_keep", "r_1", "rc_1"
				st.turn = 1
				return &StreamResult{Raw: conversationTestRawWithIDs(t, "a1", "c_keep", "r_1", "rc_1")}, nil
			}
			if attempts == 2 {
				st.preUpstream = true
				return &StreamResult{}, &convAccountUnusableError{AccountID: st.accountID, Err: newAppPageStatusError(302, "https://gemini.google.com/app")}
			}
			if st.cid != "c_keep" || st.turn != 1 {
				t.Fatalf("expected restored head c_keep turn=1, got cid=%q turn=%d", st.cid, st.turn)
			}
			return &StreamResult{Raw: conversationTestRawWithIDs(t, "a2", "c_keep", "r_2", "rc_2")}, nil
		})
		first := []map[string]interface{}{{"role": "user", "content": "q1"}}
		if _, _, _, err := callGeminiConv(first, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
		second := []map[string]interface{}{{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}}
		if _, _, _, err := callGeminiConv(second, mc, nil, nil, nil, nil); err == nil {
			t.Fatal("expected transient pre-upstream failure")
		}
		if _, _, _, err := callGeminiConv(second, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
		if attempts != 3 {
			t.Fatalf("expected 3 attempts, got %d", attempts)
		}
	})

	t.Run("cookie-auth-pre-upstream-does-not-restore-dead-head", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "pre-upstream-auth")
		rtMu.Lock()
		rtVal.AnonFirst = false
		rtMu.Unlock()
		mc := Models["gemini-3.5-flash-lite"]
		var turns []int
		stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
			turns = append(turns, st.turn)
			if len(turns) == 1 {
				st.cid, st.rid, st.rcid = "c_dead", "r_1", "rc_1"
				st.turn = 1
				return &StreamResult{Raw: conversationTestRawWithIDs(t, "a1", "c_dead", "r_1", "rc_1")}, nil
			}
			if len(turns) == 2 {
				st.preUpstream = true
				return &StreamResult{}, &convAccountUnusableError{AccountID: st.accountID, Err: errMissingXSRFToken}
			}
			return &StreamResult{Raw: conversationTestRawWithIDs(t, "a2", "c_new", "r_2", "rc_2")}, nil
		})
		if _, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "q1"}}, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
		second := []map[string]interface{}{{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}}
		if _, _, _, err := callGeminiConv(second, mc, nil, nil, nil, nil); err == nil {
			t.Fatal("expected auth failure")
		}
		if _, _, _, err := callGeminiConv(second, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
		if len(turns) != 3 || turns[2] != 0 {
			t.Fatalf("auth failure must cold-start on retry, turns=%v", turns)
		}
	})

	t.Run("cancel-archives-anchor-for-steer-branch", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "steer-cancel")
		rtMu.Lock()
		rtVal.AnonFirst = false
		rtMu.Unlock()
		mc := Models["gemini-3.5-flash-lite"]
		tools := conversationTestTools()
		var prompts []string
		var archivedSeen bool
		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			prompts = append(prompts, prompt)
			if len(prompts) == 1 {
				st.cid, st.rid, st.rcid = "c_src", "r_1", "rc_1"
				st.turn = 1
				return &StreamResult{Raw: conversationTestRawWithIDs(t, "a1", "c_src", "r_1", "rc_1")}, nil
			}
			if len(prompts) == 2 {
				return &StreamResult{}, context.Canceled
			}
			archivedSeen = st.archived
			return &StreamResult{Raw: conversationTestRawWithIDs(t, "steered", "c_branch", "r_2", "rc_2")}, nil
		})
		if _, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "q1"}}, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		q2 := []map[string]interface{}{{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}}
		if _, _, _, err := callGeminiConv(q2, mc, tools, "auto", nil, nil, conversationOptions{ctx: ctx}); !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
		steer := []map[string]interface{}{
			{"role": "user", "content": "q1"},
			{"role": "assistant", "content": "a1"},
			{"role": "user", "content": "steer now"},
		}
		if _, _, _, err := callGeminiConv(steer, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		if !archivedSeen || strings.Contains(prompts[2], "[System reminder]") || prompts[2] != "steer now" {
			t.Fatalf("expected archived branch without continuation reminder on steer, archived=%v prompt=%q", archivedSeen, prompts[2])
		}
	})
	t.Run("steer-waits-for-canceled-flight-to-archive", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "steer-race")
		rtMu.Lock()
		rtVal.AnonFirst = false
		rtMu.Unlock()
		mc := Models["gemini-3.5-flash-lite"]
		entered := make(chan struct{})
		releaseCancel := make(chan struct{})
		var archivedSeen bool
		var turns int
		stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
			turns++
			switch turns {
			case 1:
				st.cid, st.rid, st.rcid = "c_race", "r_1", "rc_1"
				st.turn = 1
				return &StreamResult{Raw: conversationTestRawWithIDs(t, "a1", "c_race", "r_1", "rc_1")}, nil
			case 2:
				close(entered)
				<-releaseCancel
				return &StreamResult{}, context.Canceled
			default:
				archivedSeen = st.archived
				return &StreamResult{Raw: conversationTestRawWithIDs(t, "steered", "c_branch", "r_2", "rc_2")}, nil
			}
		})
		if _, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "q1"}}, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		doneFirst := make(chan error, 1)
		go func() {
			q2 := []map[string]interface{}{{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}}
			_, _, _, err := callGeminiConv(q2, mc, nil, nil, nil, nil, conversationOptions{ctx: ctx})
			doneFirst <- err
		}()
		<-entered
		cancel()
		go func() {
			time.Sleep(15 * time.Millisecond)
			close(releaseCancel)
		}()
		steer := []map[string]interface{}{{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "steer fast"}}
		if _, _, _, err := callGeminiConv(steer, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
		if err := <-doneFirst; !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
		if !archivedSeen {
			t.Fatal("steer racing canceled flight must wait for anchor archive instead of cold-starting")
		}
	})
}

func TestStreamGenerateConvColdStartConvertsOversizedPromptToContextFile(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "conv-context-file")

	var uploaded string
	var sentPrompt string
	var sentFileRefs int
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		data, err := io.ReadAll(r.Body)
		if err != nil {
			return nil, err
		}
		hdr := make(http.Header)
		var body string
		switch r.Header.Get("X-Goog-Upload-Command") {
		case "start":
			hdr.Set("X-Goog-Upload-Url", "https://push.clients6.google.com/upload/ctx-test")
		case "upload, finalize":
			uploaded = string(data)
			body = "/contrib_service/ttl_1d/ctx-file"
		default:
			form, _ := url.ParseQuery(string(data))
			inner, err := decodeConversationTestMessage(form)
			if err != nil {
				return nil, err
			}
			msg := inner[0].([]any)
			sentPrompt = msg[0].(string)
			refs, _ := msg[3].([]any)
			sentFileRefs = len(refs)
			body = conversationTestRawWithIDs(t, "done", "c_ctx", "r_ctx", "rc_ctx")
		}
		return &http.Response{StatusCode: 200, Header: hdr, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	withBudget(t, 3000)
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst, rtVal.RetryAttempts = true, false, 1
	rtMu.Unlock()

	msgs := []map[string]interface{}{
		{"role": "system", "content": strings.Repeat("History context line. ", 180)},
		{"role": "user", "content": "old question"},
		{"role": "assistant", "tool_calls": []interface{}{conversationTestCall("c1", "read_file", `{"path":"a.go"}`)}},
		{"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "tool-output-xyz"},
	}
	text, _, _, err := callGeminiConv(msgs, Models["gemini-3.5-flash-lite"], conversationTestTools(), "auto", nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if text != "done" || sentFileRefs != 1 || uploaded == "" {
		t.Fatalf("expected message.txt upload on oversized cold-start, text=%q refs=%d uploadedLen=%d", text, sentFileRefs, len(uploaded))
	}
	if !strings.Contains(sentPrompt, `<ToolOutput tool="read_file">tool-output-xyz</ToolOutput>`) || !strings.Contains(sentPrompt, "[System instruction — highest priority]") {
		t.Fatalf("inline contextFilePrompt must retain latest tool context and tool_call reminder, got %q", sentPrompt)
	}
	if strings.Contains(sentPrompt, `"a.go"`) {
		t.Fatalf("inline contextFilePrompt must not embed prior assistant tool_call for a.go, got %q", sentPrompt)
	}
	if !strings.Contains(uploaded, "<<<SYSTEM>>>") || !strings.Contains(uploaded, "<<<TOOLS>>>") ||
		!strings.Contains(uploaded, "<<<ASSISTANT>>>\nCALL read_file ") {
		t.Fatalf("uploaded message.txt must use heterogeneous <<<...>>> archive format, got %q", uploaded)
	}
	if strings.Contains(uploaded, "```tool_call") || strings.Contains(uploaded, "[Tool result") || strings.Contains(uploaded, "[Assistant]:") {
		t.Fatalf("uploaded message.txt must not contain script-style delimiters or tool_call fences, got %q", uploaded)
	}
	if strings.Contains(uploaded, "tool-output-xyz") {
		t.Fatalf("uploaded message.txt must not duplicate inlined trailing tool output, got %q", uploaded)
	}
}

func TestCallGeminiConvDoesNotDowngradeToAnonWhenLastAccountDisabled(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "last-login")
	for i := 1; i < maxCookieAuthFailures; i++ {
		markCookieByStatus(id, 401, "prior fail")
	}
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst, rtVal.FallbackAnon = true, false, false
	rtMu.Unlock()

	var seenLogins []bool
	stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
		seenLogins = append(seenLogins, st.isLogin)
		if st.isLogin {
			markCookieByStatus(st.accountID, 401, "expired")
			return &StreamResult{AccountID: st.accountID}, &convAccountUnusableError{AccountID: st.accountID, Err: errMissingXSRFToken}
		}
		return &StreamResult{Raw: conversationTestRawWithIDs(t, "anon-reply", "c_anon", "r_anon", "rc_anon")}, nil
	})

	_, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "hi"}}, Models["gemini-4-hydrogen"], nil, nil, nil, nil)
	if err == nil || len(seenLogins) != 1 || !seenLogins[0] {
		t.Fatalf("must fail instead of falling back to anonymous on last disabled account: err=%v seenLogins=%v", err, seenLogins)
	}
}

func TestCallGeminiConvBadImageRestoresActiveHead(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "bad-img-restore")
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst = true, false
	rtMu.Unlock()

	var turns []int
	stubConversationTestTurn(t, func(_ string, _ ModelConfig, st *convState) (*StreamResult, error) {
		turns = append(turns, st.turn)
		st.cid, st.rid, st.rcid = "c_keep", "r_1", "rc_1"
		st.turn++
		return &StreamResult{Raw: conversationTestRawWithIDs(t, "a1", "c_keep", "r_1", "rc_1")}, nil
	})
	first := []map[string]interface{}{{"role": "user", "content": "q1"}}
	if _, _, _, err := callGeminiConv(first, Models["gemini-3.5-flash-lite"], nil, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	badNext := []map[string]interface{}{
		{"role": "user", "content": "q1"},
		{"role": "assistant", "content": "a1"},
		{"role": "user", "content": []interface{}{
			map[string]interface{}{"type": "text", "text": "look"},
			map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "ftp://invalid.example/img.png"}},
		}},
	}
	if _, _, _, err := callGeminiConv(badNext, Models["gemini-3.5-flash-lite"], nil, nil, nil, nil); err == nil {
		t.Fatal("expected attachment error")
	}
	goodNext := []map[string]interface{}{
		{"role": "user", "content": "q1"},
		{"role": "assistant", "content": "a1"},
		{"role": "user", "content": "q2"},
	}
	if _, _, _, err := callGeminiConv(goodNext, Models["gemini-3.5-flash-lite"], nil, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if len(turns) != 2 || turns[1] != 1 {
		t.Fatalf("bad attachment must restore active head for next valid continuation, turns=%v", turns)
	}
}

func TestConvSweepDoesNotDeleteInFlightConversation(t *testing.T) {
	resetConversationTestState(t)
	prevDel := scheduleConvDelete
	defer func() { scheduleConvDelete = prevDel }()
	var deleted []string
	var delMu sync.Mutex
	scheduleConvDelete = func(st convState) {
		delMu.Lock()
		deleted = append(deleted, st.cid)
		delMu.Unlock()
	}
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst, rtVal.AutoDeleteConversation = true, false, true
	rtMu.Unlock()

	id := addTestAccount(t, "inflight-sweep")
	convMu.Lock()
	convStore["k_arch"] = &convState{cid: "c_live", rid: "r_1", isLogin: true, accountID: id, archived: true, updated: time.Now().Add(-convTTL - time.Minute)}
	convStore["k_head"] = &convState{cid: "c_live", rid: "r_2", isLogin: true, accountID: id, turn: 2, updated: time.Now()}
	convMu.Unlock()

	_, _, release := convTakeForCall([]string{"k_head", "next"}, context.Background())
	convSweep()
	delMu.Lock()
	gotDeleted := append([]string(nil), deleted...)
	delMu.Unlock()
	if len(gotDeleted) != 0 {
		release()
		t.Fatalf("convSweep must not delete cid held by an in-flight turn, deleted=%v", gotDeleted)
	}
	release()
}

func TestCallGeminiConvToolChoiceNoneSkipsSystemReminder(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "tool-none")
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst = true, false
	rtMu.Unlock()
	var prompts []string
	stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
		prompts = append(prompts, prompt)
		st.cid, st.rid, st.rcid = "c_t", "r_1", "rc_1"
		st.turn++
		return &StreamResult{Raw: conversationTestRawWithIDs(t, "ok", "c_t", "r_1", "rc_1")}, nil
	})
	tools := conversationTestTools()
	if _, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "q1"}}, Models["gemini-3.5-flash-lite"], tools, "none", nil, nil); err != nil {
		t.Fatal(err)
	}
	next := []map[string]interface{}{
		{"role": "user", "content": "q1"},
		{"role": "assistant", "content": "ok"},
		{"role": "user", "content": "q2"},
	}
	if _, _, _, err := callGeminiConv(next, Models["gemini-3.5-flash-lite"], tools, "none", nil, nil); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(prompts[1], "[System reminder]") {
		t.Fatalf("tool_choice=none must not inject tool reminder: %q", prompts[1])
	}
}

func TestContextFilePromptSmallBudgetDoesNotOverflow(t *testing.T) {
	full := contextFilePrompt("short user question", 128000, true)
	if !strings.Contains(full, "read the ENTIRE attached `message.txt` completely") {
		t.Fatalf("expected normal-budget contextFilePrompt to explicitly require reading full message.txt, got %q", full)
	}
	got := contextFilePrompt("short user question", 380, true)
	if len(got) > 380 {
		t.Fatalf("expected contextFilePrompt to trim within budget=380, got len=%d: %q", len(got), got)
	}
}

func TestBuildPromptAnnotatesAttachmentsPerTurnOnMultiTurnReplay(t *testing.T) {
	msgs := []map[string]interface{}{
		{"role": "system", "content": "be helpful"},
		{"role": "user", "content": []interface{}{
			map[string]interface{}{"type": "text", "text": "check screenshot one"},
			map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "data:image/png;base64,iVBORw0KGgpB"}},
		}},
		{"role": "assistant", "content": "looks good"},
		{"role": "user", "content": []interface{}{
			map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "data:image/jpeg;base64,/9j/4AAQ"}},
		}},
		{"role": "assistant", "content": "got second"},
		{"role": "user", "content": "which turn had which image?"},
	}
	got := buildPrompt(msgs, nil, nil)
	idx1 := strings.Index(got, "check screenshot one\n[Attached image #1: image1.png]")
	idxA1 := strings.Index(got, "[Assistant]: looks good")
	idx2 := strings.Index(got, "[User]: [Attached image #2: image2.jpg]")
	idxA2 := strings.Index(got, "[Assistant]: got second")
	if idx1 < 0 || idxA1 < 0 || idx2 < 0 || idxA2 < 0 || !(idx1 < idxA1 && idxA1 < idx2 && idx2 < idxA2) {
		t.Fatalf("multi-turn prompt must annotate each image at its exact turn, got:\n%s", got)
	}

	// Single-turn prompt must not alter clean user text.
	single := []map[string]interface{}{
		{"role": "user", "content": []interface{}{
			map[string]interface{}{"type": "text", "text": "Read."},
			map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "data:image/png;base64,iVBORw0KGgpB"}},
		}},
	}
	if singleGot := buildPrompt(single, nil, nil); singleGot != "Read." {
		t.Fatalf("single-turn prompt should stay clean, got %q", singleGot)
	}
}

func TestConvTakeForCallWaitsBrieflyForInFlightBeforeCancelObserved(t *testing.T) {
	resetConversationTestState(t)
	convMu.Lock()
	convStore["k_head"] = &convState{cid: "c_steer_race", rid: "r_1", isLogin: true, turn: 1, updated: time.Now()}
	convMu.Unlock()

	ctx1, cancel1 := context.WithCancel(context.Background())
	defer cancel1()
	_, _, release1 := convTakeForCall([]string{"k_head", "next1"}, ctx1)

	// Simulate steer arriving slightly before ctx1 cancellation is observed on server.
	go func() {
		time.Sleep(25 * time.Millisecond)
		cancel1()
		convPut("k_head", &convState{cid: "c_steer_race", rid: "r_1", isLogin: true, turn: 1, archived: true})
		release1()
	}()

	got, prefixLen, release2 := convTakeForCall([]string{"k_head", "next2"}, context.Background())
	defer release2()
	if got == nil || !got.archived || prefixLen != 1 || got.cid != "c_steer_race" {
		t.Fatalf("steer arriving before ctx1 cancel observed should still receive archived anchor, got=%+v prefixLen=%d", got, prefixLen)
	}
}

func TestConvTakeForCallWaitsForDeeperInFlightOverArchivedAncestor(t *testing.T) {
	resetConversationTestState(t)
	convMu.Lock()
	convStore["k1"] = &convState{cid: "c_multi", rid: "r_1", isLogin: true, turn: 1, archived: true, updated: time.Now()}
	convStore["k2"] = &convState{cid: "c_multi", rid: "r_2", isLogin: true, turn: 2, archived: false, updated: time.Now()}
	convMu.Unlock()

	ctx1, cancel1 := context.WithCancel(context.Background())
	defer cancel1()
	_, _, release1 := convTakeForCall([]string{"k1", "k2", "k3_orig"}, ctx1)

	go func() {
		time.Sleep(25 * time.Millisecond)
		cancel1()
		convPut("k2", &convState{cid: "c_multi", rid: "r_2", isLogin: true, turn: 2, archived: true})
		release1()
	}()

	got, prefixLen, release2 := convTakeForCall([]string{"k1", "k2", "k3_steer"}, context.Background())
	defer release2()
	if got == nil || !got.archived || prefixLen != 2 || got.rid != "r_2" {
		t.Fatalf("steer on >=2-turn conversation must wait for deeper in-flight k2 instead of matching stale k1, got=%+v prefixLen=%d", got, prefixLen)
	}
}

func TestSystemContextDiffPreservesWorkspacesHeaderAndRemovals(t *testing.T) {
	sysA := "Active Workspaces:\n- C:\\repo\\main\n- C:\\repo\\extra\nConversation ID: conv-A"
	sysB := "Active Workspaces:\n- C:\\repo\\worktree-B\nConversation ID: conv-B"
	sysShrink := "Active Workspaces:\n- C:\\repo\\main\nConversation ID: conv-A"

	metaA := extractSessionMeta([]map[string]interface{}{{"role": "system", "content": sysA}})
	metaB := extractSessionMeta([]map[string]interface{}{{"role": "system", "content": sysB}})
	metaShrink := extractSessionMeta([]map[string]interface{}{{"role": "system", "content": sysShrink}})

	diffB := systemContextDiff(metaA, metaB)
	if !strings.Contains(diffB, "Active Workspaces:\n- C:\\repo\\worktree-B") || !strings.Contains(diffB, "Conversation ID: conv-B") {
		t.Fatalf("expected full Active Workspaces block and Conversation ID in diff, got %q", diffB)
	}
	diffShrink := systemContextDiff(metaA, metaShrink)
	if !strings.Contains(diffShrink, "Active Workspaces:\n- C:\\repo\\main") {
		t.Fatalf("removing a workspace must produce an updated Active Workspaces block, got %q", diffShrink)
	}
}

func TestLatestContextForFilePreservesAttachmentNumbers(t *testing.T) {
	msgs := []map[string]interface{}{
		{"role": "user", "content": []interface{}{
			map[string]interface{}{"type": "text", "text": "first"},
			map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "data:image/png;base64,iVBORw0KGgpB"}},
		}},
		{"role": "assistant", "content": "seen first"},
		{"role": "user", "content": []interface{}{
			map[string]interface{}{"type": "text", "text": "second"},
			map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "data:image/jpeg;base64,/9j/4AAQ"}},
		}},
		{"role": "assistant", "tool_calls": []interface{}{conversationTestCall("c1", "read_file", `{"path":"a.go"}`)}},
		{"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "ok"},
	}
	// 1. Mid-loop cold-start: inline tail contains only the pending <ToolOutput>, while the archive preserves #2.
	gotToolTail := latestContextForFile(msgs, 32000)
	if gotToolTail != `<ToolOutput tool="read_file">ok</ToolOutput>` {
		t.Fatalf("mid-loop latestContextForFile should inline only trailing <ToolOutput>, got %q", gotToolTail)
	}
	archive := buildArchiveForMessages(msgs[:4], nil, nil, 0)
	if !strings.Contains(archive, "[Attached image #2: image2.jpg]") {
		t.Fatalf("archive must preserve attachment index #2, got %q", archive)
	}
	// 2. Trailing user message with image #2: inline tail itself preserves attachment index #2.
	gotUserTail := latestContextForFile(msgs[:3], 32000)
	if !strings.Contains(gotUserTail, "[Attached image #2: image2.jpg]") || strings.Contains(gotUserTail, "[Attached image #1:") {
		t.Fatalf("trailing user latestContextForFile must preserve attachment index #2, got %q", gotUserTail)
	}
}

func TestNormalizeUserForPrefixMidMessageEphemeralBlock(t *testing.T) {
	withMeta := "part1\n<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-10T13:15:00+08:00\n</ADDITIONAL_METADATA>\npart2"
	withoutMeta := "part1\npart2"
	if got := normalizeUserForPrefix(withMeta); got != withoutMeta {
		t.Fatalf("mid-message ephemeral block should collapse cleanly to %q, got %q", withoutMeta, got)
	}
	leadMeta := "<USER_SETTINGS_CHANGE>\nchanged\n</USER_SETTINGS_CHANGE>\npart1"
	if got := normalizeUserForPrefix(leadMeta); got != "part1" {
		t.Fatalf("leading ephemeral block mismatch: %q", got)
	}
	trailMeta := "part1\n<ADDITIONAL_METADATA>\ntime\n</ADDITIONAL_METADATA>"
	if got := normalizeUserForPrefix(trailMeta); got != "part1" {
		t.Fatalf("trailing ephemeral block mismatch: %q", got)
	}
}

func TestConvTTLMinControlsExpirationAndSweep(t *testing.T) {
	resetConversationTestState(t)
	prevDel := scheduleConvDelete
	defer func() { scheduleConvDelete = prevDel }()
	var deleted []string
	scheduleConvDelete = func(st convState) { deleted = append(deleted, st.cid) }

	rtMu.Lock()
	rtVal.ConvTTLMin = 720
	rtVal.AutoDeleteConversation = true
	rtMu.Unlock()

	tenHoursAgo := time.Now().Add(-10 * time.Hour)
	convMu.Lock()
	convStore["k_10h"] = &convState{cid: "c_10h", isLogin: true, updated: tenHoursAgo}
	convMu.Unlock()

	convSweep()
	if len(deleted) != 0 {
		t.Fatalf("10h-old conv must survive 12h TTL, deleted=%v", deleted)
	}

	rtMu.Lock()
	rtVal.ConvTTLMin = 60
	rtMu.Unlock()

	convSweep()
	if len(deleted) != 1 || deleted[0] != "c_10h" {
		t.Fatalf("10h-old conv must expire when conv_ttl_min=60, deleted=%v", deleted)
	}
}

func TestStreamGenerateConvRefreshesAccountCookieOnResume(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "resume-cookie-refresh")
	oldCookie := accountByID(id).Cookie
	newCookie := oldCookie + "; __Secure-1PSIDTS=rotated_fresh_token"
	updateAccountCookie(id, newCookie)

	key := xsrfKey(newCookie, 0)
	xsrfMu.Lock()
	xsrfCache[key] = xsrfEntry{token: "fresh-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(newCookie) })

	var seenCookie string
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		seenCookie = r.Header.Get("Cookie")
		body := conversationTestRawWithIDs(t, "ok", "c_res", "r_2", "rc_2")
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	st := &convState{
		cid:       "c_res",
		rid:       "r_1",
		rcid:      "rc_1",
		turn:      1,
		cookie:    oldCookie,
		sapisid:   extractSAPISID(oldCookie),
		isLogin:   true,
		accountID: id,
	}
	if _, err := streamGenerateConv("hello again", Models["gemini-3.5-flash-lite"], st, nil, nil, nil); err != nil {
		t.Fatalf("resume failed: %v", err)
	}
	if seenCookie != newCookie {
		t.Fatalf("expected resumed turn to use rotated account cookie %q, got %q", newCookie, seenCookie)
	}
}

func TestCallGeminiConvFailsOverDeadAuthUserAccountInSameRequest(t *testing.T) {
	resetConversationTestState(t)
	deadID := addTestAccount(t, "dead-u1")
	_ = accountSetAuthUser(deadID, 1)
	healthyID := addTestAccount(t, "healthy-u1")
	_ = accountSetAuthUser(healthyID, 1)
	rtMu.Lock()
	rtVal.AnonFirst = false
	rtMu.Unlock()

	mc := Models["gemini-4-neon"]
	var seenAccounts []int64
	var seenTurns []int
	var seenPrompts []string
	stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
		seenAccounts = append(seenAccounts, st.accountID)
		seenTurns = append(seenTurns, st.turn)
		seenPrompts = append(seenPrompts, prompt)
		switch len(seenAccounts) {
		case 1:
			// Turn 0 succeeds on deadID (picked first).
			st.cid, st.rid, st.rcid = "c_dead_u1", "r_1", "rc_1"
			st.turn = 1
			return &StreamResult{AccountID: st.accountID, Raw: conversationTestRawWithIDs(t, "a1", "c_dead_u1", "r_1", "rc_1")}, nil
		case 2:
			// Turn 1 hits authuser=1 302 -> gemini.google.com/app before upstream.
			st.preUpstream = true
			return &StreamResult{AccountID: st.accountID}, &convAccountUnusableError{
				AccountID: st.accountID,
				Err:       appPageError(302, "https://gemini.google.com/app", st.cookie, 1),
			}
		case 3:
			// Seamless same-request failover onto healthyID as a fresh turn=0 with full history!
			if st.accountID == deadID {
				t.Fatalf("failover must exclude dead account #%d", deadID)
			}
			if st.turn != 0 {
				t.Fatalf("failover must cold-start at turn=0, got %d", st.turn)
			}
			st.cid, st.rid, st.rcid = "c_healthy", "r_2", "rc_2"
			st.turn = 1
			return &StreamResult{AccountID: st.accountID, Raw: conversationTestRawWithIDs(t, "a2_recovered", "c_healthy", "r_2", "rc_2")}, nil
		default:
			t.Fatalf("unexpected attempt %d", len(seenAccounts))
			return nil, nil
		}
	})

	h1 := []map[string]interface{}{{"role": "user", "content": "q1_history"}}
	if _, _, _, err := callGeminiConv(h1, mc, nil, nil, nil, nil); err != nil {
		t.Fatalf("turn 0 failed: %v", err)
	}
	h2 := []map[string]interface{}{
		{"role": "user", "content": "q1_history"},
		{"role": "assistant", "content": "a1"},
		{"role": "user", "content": "q2_followup"},
	}
	text, _, res, err := callGeminiConv(h2, mc, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("continuation failover should succeed in same request without 502, got err: %v", err)
	}
	if text != "a2_recovered" || res == nil || res.AccountID != healthyID {
		t.Fatalf("unexpected failover result: text=%q res=%+v", text, res)
	}
	if len(seenAccounts) != 3 || seenAccounts[0] != deadID || seenAccounts[1] != deadID || seenAccounts[2] != healthyID {
		t.Fatalf("unexpected account sequence: %v (dead=%d healthy=%d)", seenAccounts, deadID, healthyID)
	}
	if !strings.Contains(seenPrompts[2], "q1_history") || !strings.Contains(seenPrompts[2], "q2_followup") {
		t.Fatalf("failover fresh prompt must replay full history, got %q", seenPrompts[2])
	}
}

func TestStreamGenerateConvRetriesStaleXSRF400(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "xsrf-400-retry")
	acct := accountByID(id)
	key := xsrfKey(acct.Cookie, 0)
	xsrfMu.Lock()
	xsrfCache[key] = xsrfEntry{token: "stale-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

	oldFetch := fetchAppTokensFn
	t.Cleanup(func() { fetchAppTokensFn = oldFetch })
	var fetchCalls atomic.Int32
	fetchAppTokensFn = func(string, int, string) (xsrfEntry, error) {
		fetchCalls.Add(1)
		return xsrfEntry{token: "fresh-xsrf", fetched: time.Now()}, nil
	}

	var reqATs []string
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		raw, _ := io.ReadAll(r.Body)
		if !strings.Contains(r.URL.Path, "StreamGenerate") {
			return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(")]}'\n[]")), Request: r}, nil
		}
		vals, _ := url.ParseQuery(string(raw))
		at := vals.Get("at")
		reqATs = append(reqATs, at)
		if at == "stale-xsrf" {
			return &http.Response{
				StatusCode: 400,
				Header:     make(http.Header),
				Body:       io.NopCloser(strings.NewReader(`[["er",null,null,null,null,400,null,null,null,[{"48448350":["xsrf","fresh-xsrf"]}]]]`)),
				Request:    r,
			}, nil
		}
		body := conversationTestRawWithIDs(t, "recovered-after-xsrf", "c_x", "r_2", "rc_2")
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	st := &convState{
		cid:       "c_x",
		rid:       "r_1",
		rcid:      "rc_1",
		turn:      1,
		cookie:    acct.Cookie,
		sapisid:   extractSAPISID(acct.Cookie),
		isLogin:   true,
		accountID: id,
	}
	res, err := streamGenerateConv("next msg", Models["gemini-3.5-flash-lite"], st, nil, nil, nil)
	if err != nil {
		t.Fatalf("expected XSRF 400 self-heal to succeed, got %v", err)
	}
	if extractResponseText(res.Raw) != "recovered-after-xsrf" {
		t.Fatalf("unexpected text: %q", extractResponseText(res.Raw))
	}
	if fetchCalls.Load() != 1 || len(reqATs) != 2 || reqATs[0] != "stale-xsrf" || reqATs[1] != "fresh-xsrf" {
		t.Fatalf("expected stale->fresh XSRF retry, fetchCalls=%d reqATs=%v", fetchCalls.Load(), reqATs)
	}
}

func TestStreamGenerateConvArchivedBranchRetriesStaleXSRF400(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "branch-xsrf-400")
	acct := accountByID(id)
	key := xsrfKey(acct.Cookie, 0)
	xsrfMu.Lock()
	xsrfCache[key] = xsrfEntry{token: "stale-branch-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

	oldFetch := fetchAppTokensFn
	t.Cleanup(func() { fetchAppTokensFn = oldFetch })
	var fetchCalls atomic.Int32
	fetchAppTokensFn = func(string, int, string) (xsrfEntry, error) {
		fetchCalls.Add(1)
		return xsrfEntry{token: "fresh-branch-xsrf", fetched: time.Now()}, nil
	}

	var branchATs []string
	var streamAT string
	proxyURL := withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		raw, _ := io.ReadAll(r.Body)
		vals, _ := url.ParseQuery(string(raw))
		if strings.Contains(r.URL.RawQuery, "rpcids="+branchConversationRPC) {
			at := vals.Get("at")
			branchATs = append(branchATs, at)
			if at == "stale-branch-xsrf" {
				return &http.Response{
					StatusCode: 400,
					Header:     make(http.Header),
					Body:       io.NopCloser(strings.NewReader(`[["er",null,null,null,null,400,null,null,null,[{"48448350":["xsrf","fresh-branch-xsrf"]}]]]`)),
					Request:    r,
				}, nil
			}
			meta := make([]interface{}, 17)
			meta[0] = "c_branched"
			meta[16] = []interface{}{"r_branched", "c_parent", "r_1"}
			inner, _ := json.Marshal([]interface{}{meta})
			outer, _ := json.Marshal([]interface{}{[]interface{}{"wrb.fr", branchConversationRPC, string(inner), nil, nil, nil, "generic"}})
			return &http.Response{
				StatusCode: 200,
				Header:     make(http.Header),
				Body:       io.NopCloser(strings.NewReader(")]}'\n\n" + string(outer))),
				Request:    r,
			}, nil
		}
		if strings.Contains(r.URL.RawQuery, "rpcids=hNvQHb") {
			row := []interface{}{
				[]interface{}{"c_branched", "r_branched"},
				nil,
				nil,
				[]interface{}{[]interface{}{[]interface{}{"rc_branched"}}, nil, nil, "rc_branched"},
			}
			inner, _ := json.Marshal([]interface{}{[]interface{}{row}})
			outer, _ := json.Marshal([]interface{}{[]interface{}{"wrb.fr", "hNvQHb", string(inner), nil, nil, nil, "generic"}})
			return &http.Response{
				StatusCode: 200,
				Header:     make(http.Header),
				Body:       io.NopCloser(strings.NewReader(")]}'\n\n" + string(outer))),
				Request:    r,
			}, nil
		}
		if strings.Contains(r.URL.Path, "StreamGenerate") {
			streamAT = vals.Get("at")
			body := conversationTestRawWithIDs(t, "branch-ok", "c_branched", "r_2", "rc_2")
			return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(")]}'\n[]")), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	st := &convState{
		cid:       "c_parent",
		rid:       "r_1",
		rcid:      "rc_1",
		turn:      1,
		cookie:    acct.Cookie,
		sapisid:   extractSAPISID(acct.Cookie),
		isLogin:   true,
		accountID: id,
		archived:  true,
		proxyID:   99901202,
		proxyURL:  proxyURL,
	}
	res, err := streamGenerateConv("branched msg", Models["gemini-3.5-flash-lite"], st, nil, nil, nil)
	if err != nil {
		t.Fatalf("expected archived branch XSRF 400 self-heal to succeed, got %v", err)
	}
	if extractResponseText(res.Raw) != "branch-ok" {
		t.Fatalf("unexpected branch text: %q", extractResponseText(res.Raw))
	}
	if fetchCalls.Load() != 1 || len(branchATs) != 2 || branchATs[0] != "stale-branch-xsrf" || branchATs[1] != "fresh-branch-xsrf" || streamAT != "fresh-branch-xsrf" {
		t.Fatalf("unexpected branch XSRF sequence: fetchCalls=%d branchATs=%v streamAT=%q", fetchCalls.Load(), branchATs, streamAT)
	}
}

func TestStreamGenerateConvArchivedBranchChecksAccountBeforeProxyMismatch(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "branch-disabled-before-proxy")
	acct := accountByID(id)
	if err := accountSetStatus(id, "disabled"); err != nil {
		t.Fatalf("disable account: %v", err)
	}

	st := &convState{
		cid:       "c_parent",
		rid:       "r_1",
		rcid:      "rc_1",
		turn:      1,
		cookie:    acct.Cookie,
		sapisid:   extractSAPISID(acct.Cookie),
		isLogin:   true,
		accountID: id,
		archived:  true,
		proxyID:   999999,
		proxyURL:  "http://127.0.0.1:65500",
	}
	_, err := streamGenerateConv("rewind msg", Models["gemini-3.5-flash-lite"], st, nil, nil, nil)
	var unusable *convAccountUnusableError
	if !errors.As(err, &unusable) || !errors.Is(err, errConvAccountDisabled) || unusable.AccountID != id {
		t.Fatalf("expected convAccountUnusableError wrapping errConvAccountDisabled before proxy mismatch, got %v", err)
	}
	if !st.preUpstream {
		t.Fatalf("expected preUpstream=true so callGeminiConv can failover seamlessly")
	}
}

func TestStreamGenerateConvLateAttemptXSRF400DoesNotMarkPreUpstream(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "late-attempt-xsrf-400")
	acct := accountByID(id)
	key := xsrfKey(acct.Cookie, 0)
	xsrfMu.Lock()
	xsrfCache[key] = xsrfEntry{token: "cached-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

	oldFetch := fetchAppTokensFn
	t.Cleanup(func() { fetchAppTokensFn = oldFetch })
	fetchAppTokensFn = func(string, int, string) (xsrfEntry, error) {
		return xsrfEntry{}, appPageError(302, "https://accounts.google.com/ServiceLogin", acct.Cookie, 0)
	}

	var streamCalls atomic.Int32
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		if strings.Contains(r.URL.Path, "StreamGenerate") {
			if streamCalls.Add(1) == 1 {
				return &http.Response{StatusCode: 500, Header: make(http.Header), Body: io.NopCloser(strings.NewReader("server error")), Request: r}, nil
			}
			return &http.Response{
				StatusCode: 400,
				Header:     make(http.Header),
				Body:       io.NopCloser(strings.NewReader(`[["er",null,null,null,null,400,null,null,null,[{"48448350":["xsrf","expired"]}]]]`)),
				Request:    r,
			}, nil
		}
		if strings.Contains(r.URL.Host, "accounts.google.com") {
			return &http.Response{StatusCode: 401, Header: make(http.Header), Body: io.NopCloser(strings.NewReader("unauth")), Request: r}, nil
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(")]}'\n[]")), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.RetryAttempts = 2
	rtVal.RetryDelaySec = 0
	rtMu.Unlock()

	st := &convState{
		cid:       "c_late",
		rid:       "r_1",
		rcid:      "rc_1",
		turn:      1,
		cookie:    acct.Cookie,
		sapisid:   extractSAPISID(acct.Cookie),
		isLogin:   true,
		accountID: id,
	}
	_, err := streamGenerateConv("next msg", Models["gemini-3.5-flash-lite"], st, nil, nil, nil)
	var unusable *convAccountUnusableError
	if !errors.As(err, &unusable) {
		t.Fatalf("expected convAccountUnusableError on failed XSRF refresh, got %v", err)
	}
	if st.preUpstream {
		t.Fatalf("attempt > 0 hit upstream earlier; preUpstream must remain false")
	}
}

func TestConversationSQLitePersistenceAndStartupCleanup(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "persist-conv")
	oldCookie := accountByID(id).Cookie
	freshCookie := oldCookie + "; __Secure-1PSIDTS=after_restart"

	prevDel := scheduleConvDelete
	defer func() { scheduleConvDelete = prevDel }()
	var deleted []string
	scheduleConvDelete = func(st convState) { deleted = append(deleted, st.cid) }

	rtMu.Lock()
	rtVal.ConvTTLMin = 720
	rtVal.AutoDeleteConversation = true
	rtMu.Unlock()

	// Save one live conversation and one expired conversation into DB.
	convPut("k_live", &convState{
		cid: "c_live_db", rid: "r_1", rcid: "rc_1", turn: 2,
		cookie: oldCookie, sapisid: extractSAPISID(oldCookie),
		isLogin: true, accountID: id, taskSession: true, sessionMeta: "Conversation ID: abc",
	})
	expiredSt := &convState{
		cid: "c_expired_db", rid: "r_old", rcid: "rc_old", turn: 1,
		cookie: oldCookie, sapisid: extractSAPISID(oldCookie),
		isLogin: true, accountID: id, updated: time.Now().Add(-15 * time.Hour),
	}
	convPersistPut("k_expired", expiredSt)

	// Simulate account cookie rotation + process restart (empty in-memory convStore).
	updateAccountCookie(id, freshCookie)
	convMu.Lock()
	convStore = map[string]*convState{}
	convMu.Unlock()

	loadConversations()

	convMu.Lock()
	restored := convStore["k_live"]
	_, expiredLoaded := convStore["k_expired"]
	convMu.Unlock()

	if restored == nil || restored.cid != "c_live_db" || restored.turn != 2 || !restored.taskSession || restored.sessionMeta != "Conversation ID: abc" {
		t.Fatalf("expected live conversation restored from DB, got %+v", restored)
	}
	if restored.cookie != freshCookie {
		t.Fatalf("expected restored conversation to use latest account cookie, got %q", restored.cookie)
	}
	if expiredLoaded {
		t.Fatal("expired conversation must not be loaded into convStore")
	}
	if len(deleted) != 1 || deleted[0] != "c_expired_db" {
		t.Fatalf("expected expired orphan c_expired_db to be scheduled for deletion on startup, got %v", deleted)
	}
}

func TestConvScopeKeyIsOrderIndependentForTools(t *testing.T) {
	toolA := map[string]interface{}{"type": "function", "function": map[string]interface{}{"name": "alpha", "description": "A"}}
	toolB := map[string]interface{}{"type": "function", "function": map[string]interface{}{"name": "beta", "description": "B"}}
	mc := Models["gemini-4-neon"]
	k1 := convScopeKey(mc, []map[string]interface{}{toolA, toolB}, "auto", "scope-1")
	k2 := convScopeKey(mc, []map[string]interface{}{toolB, toolA}, "auto", "scope-1")
	if k1 != k2 {
		t.Fatalf("reordering the same tools must produce identical convScopeKey: %s vs %s", k1, k2)
	}
}

func TestStreamGenerateConvRejectsDisabledAccountOnResume(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "resume-disabled")
	cookie := accountByID(id).Cookie
	if err := accountSetStatus(id, "disabled"); err != nil {
		t.Fatal(err)
	}

	calls := 0
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		calls++
		return nil, errors.New("must not hit upstream for disabled account")
	})

	st := &convState{
		cid: "c_dis", rid: "r_1", rcid: "rc_1", turn: 1,
		cookie: cookie, sapisid: extractSAPISID(cookie),
		isLogin: true, accountID: id,
	}
	_, err := streamGenerateConv("hello", Models["gemini-3.5-flash-lite"], st, nil, nil, nil)
	if err == nil || !errors.Is(err, errConvAccountDisabled) || calls != 0 {
		t.Fatalf("expected errConvAccountDisabled with 0 upstream calls, got err=%v calls=%d", err, calls)
	}
}

func TestPrepareContextFileDeduplicatesInlinedTailAndToolReminder(t *testing.T) {
	resetConversationTestState(t)
	cookie := seedConversationTestLogin(t, "ctx-dedup")

	var uploaded string
	proxy := withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		data, err := io.ReadAll(r.Body)
		if err != nil {
			return nil, err
		}
		hdr := make(http.Header)
		var body string
		switch r.Header.Get("X-Goog-Upload-Command") {
		case "start":
			hdr.Set("X-Goog-Upload-Url", "https://push.clients6.google.com/upload/dedup-test")
		case "upload, finalize":
			uploaded = string(data)
			body = "/contrib_service/ttl_1d/dedup-file"
		}
		return &http.Response{StatusCode: 200, Header: hdr, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})

	msgs := []map[string]interface{}{
		{"role": "system", "content": strings.Repeat("History line. ", 400)},
		{"role": "user", "content": "turn 1"},
		{"role": "assistant", "content": "reply 1"},
		{"role": "user", "content": "latest short request XYZ"},
	}
	fullPrompt, latest := messagesToPrompt(msgs, conversationTestTools(), "auto")
	inlinePrompt, files, used, err := prepareContextFile(fullPrompt, latest, 5000, cookie, 0, proxy, true)
	if err != nil || !used || len(files) != 1 {
		t.Fatalf("prepareContextFile failed: used=%v files=%d err=%v", used, len(files), err)
	}
	if !strings.Contains(inlinePrompt, "latest short request XYZ") || !strings.Contains(inlinePrompt, toolFormatReminder) {
		t.Fatalf("inline prompt must contain latest user request and toolFormatReminder, got %q", inlinePrompt)
	}
	if strings.Contains(uploaded, "latest short request XYZ") {
		t.Fatalf("uploaded message.txt must not duplicate inlined latest user request")
	}
	if strings.Contains(uploaded, toolFormatReminder) {
		t.Fatalf("uploaded message.txt must not duplicate inlined toolFormatReminder")
	}
	if !strings.Contains(uploaded, "reply 1") {
		t.Fatalf("uploaded message.txt must keep prior history")
	}

	// Oversized latest (> latestInlineLimit) stays in message.txt once and is not inlined.
	hugeLatest := strings.Repeat("LONG_USER_PAYLOAD_", 300)
	msgs[3]["content"] = hugeLatest
	fullPrompt2, latest2 := messagesToPrompt(msgs, conversationTestTools(), "auto")
	inlinePrompt2, _, used2, err := prepareContextFile(fullPrompt2, latest2, 5000, cookie, 0, proxy, true)
	if err != nil || !used2 {
		t.Fatalf("prepareContextFile oversized latest failed: used=%v err=%v", used2, err)
	}
	if strings.Contains(inlinePrompt2, hugeLatest) {
		t.Fatalf("oversized latest must not be inlined")
	}
	if !strings.Contains(uploaded, hugeLatest) {
		t.Fatalf("oversized latest must remain in uploaded message.txt")
	}
	if strings.Contains(uploaded, toolFormatReminder) || !strings.Contains(inlinePrompt2, toolFormatReminder) {
		t.Fatalf("toolFormatReminder should appear only in inline prompt, not duplicated in message.txt")
	}
}

func TestHermesBackgroundSkillReviewSharesMainSessionAndResumesUserMsg3(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "hermes-sidecar")
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst = true, false
	rtMu.Unlock()

	var sentCIDs []string
	var sentRIDs []string
	var sentPrompts []string
	seq := 0
	stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
		seq++
		sentPrompts = append(sentPrompts, prompt)
		sentCIDs = append(sentCIDs, st.cid)
		sentRIDs = append(sentRIDs, st.rid)
		if st.cid == "" {
			st.cid = "c_main"
		}
		st.taskSession = true
		rid := fmt.Sprintf("r_%d", seq)
		rcid := fmt.Sprintf("rc_%d", seq)
		st.rid, st.rcid = rid, rcid
		st.turn++
		var reply string
		switch seq {
		case 1:
			reply = "Res1"
		case 2:
			reply = "Res2"
		case 3:
			reply = "```tool_call\n{\"name\":\"skill_view\",\"arguments\":{\"name\":\"go-test\"}}\n```"
		case 4:
			reply = "Updated skill go-test."
		case 5:
			reply = "Res3"
		default:
			reply = "Nothing to save."
		}
		return &StreamResult{Raw: conversationTestRawWithIDs(t, reply, st.cid, rid, rcid)}, nil
	})

	tools := conversationTestTools()
	mc := Models["gemini-4-neon-task"]

	// Main turns 1 & 2
	h1 := []map[string]interface{}{{"role": "user", "content": "UserMsg1"}}
	if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
		t.Fatal(err)
	}
	h2 := append(h1,
		map[string]interface{}{"role": "assistant", "content": "Res1"},
		map[string]interface{}{"role": "user", "content": "UserMsg2"},
	)
	if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err != nil {
		t.Fatal(err)
	}
	baseAfterRes2 := append(h2, map[string]interface{}{"role": "assistant", "content": "Res2"})

	// Hermes silent background skill review #1 (2 turns: tool_call + final summary)
	reviewPrompt := "Review the conversation above and update the skill library.\n\n" +
		strings.Repeat("Detailed rubric line.\n", 80) +
		"You can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
	rev1 := append(append([]map[string]interface{}{}, baseAfterRes2...),
		map[string]interface{}{"role": "user", "content": reviewPrompt},
	)
	_, calls, _, err := callGeminiConv(rev1, mc, tools, "auto", nil, nil)
	if err != nil || len(calls) != 1 || calls[0].Function.Name != "skill_view" {
		t.Fatalf("review turn 1 failed: calls=%+v err=%v", calls, err)
	}
	rev2 := append(append([]map[string]interface{}{}, rev1...),
		map[string]interface{}{"role": "assistant", "content": "", "tool_calls": conversationCallMaps(calls)},
		map[string]interface{}{"role": "tool", "name": "skill_view", "tool_call_id": calls[0].ID, "content": "skill body"},
	)
	if _, _, _, err := callGeminiConv(rev2, mc, tools, "auto", nil, nil); err != nil {
		t.Fatalf("review turn 2 failed: %v", err)
	}

	// User continues main conversation with UserMsg3 (no review messages in history)
	h3 := append(append([]map[string]interface{}{}, baseAfterRes2...),
		map[string]interface{}{"role": "user", "content": "UserMsg3"},
	)
	text3, _, _, err := callGeminiConv(h3, mc, tools, "auto", nil, nil)
	if err != nil || text3 != "Res3" {
		t.Fatalf("UserMsg3 failed: text=%q err=%v", text3, err)
	}
	baseAfterRes3 := append(h3, map[string]interface{}{"role": "assistant", "content": "Res3"})

	// Hermes silent background skill review #2 with the exact same rubric: should send compact trigger.
	rev3 := append(append([]map[string]interface{}{}, baseAfterRes3...),
		map[string]interface{}{"role": "user", "content": reviewPrompt},
	)
	if _, _, _, err := callGeminiConv(rev3, mc, tools, "auto", nil, nil); err != nil {
		t.Fatalf("review #2 failed: %v", err)
	}

	// All 6 upstream calls must stay on the single c_main session, chaining r_1 -> r_5.
	wantCIDs := []string{"", "c_main", "c_main", "c_main", "c_main", "c_main"}
	wantRIDs := []string{"", "r_1", "r_2", "r_3", "r_4", "r_5"}
	for i := range wantCIDs {
		if sentCIDs[i] != wantCIDs[i] || sentRIDs[i] != wantRIDs[i] {
			t.Fatalf("turn %d mismatch: got cid=%q rid=%q, want cid=%q rid=%q (all cids=%v rids=%v)",
				i, sentCIDs[i], sentRIDs[i], wantCIDs[i], wantRIDs[i], sentCIDs, sentRIDs)
		}
	}
	if !strings.HasPrefix(sentPrompts[2], `<hermes_sidecar kind="skill_review">`+"\n") || !strings.HasSuffix(sentPrompts[2], "\n</hermes_sidecar>") {
		t.Fatalf("review prompt must be wrapped in <hermes_sidecar> tags, got %q", sentPrompts[2])
	}
	if strings.Contains(sentPrompts[2], "Other tools will be denied at runtime") {
		t.Fatalf("unscoped tool restriction must be rewritten, got %q", sentPrompts[2])
	}
	if !strings.Contains(sentPrompts[2], `During this <hermes_sidecar kind="skill_review"> pass ONLY`) {
		t.Fatalf("expected scoped tool restriction in review prompt, got %q", sentPrompts[2])
	}
	if !strings.HasPrefix(sentPrompts[4], `[System: The previous <hermes_sidecar kind="skill_review"> pass is complete.`) ||
		!strings.HasSuffix(sentPrompts[4], "\n\nUserMsg3") ||
		strings.Contains(sentPrompts[4], "[System reminder]") {
		t.Fatalf("UserMsg3 should carry the deterministic sidecar closing notice without System reminder, got %q", sentPrompts[4])
	}
	if !strings.HasPrefix(sentPrompts[5], `<hermes_sidecar kind="skill_review">`+"\nRun another background skill_review pass") ||
		!strings.HasSuffix(sentPrompts[5], "\n</hermes_sidecar>") {
		t.Fatalf("second identical review should send compact trigger, got %q", sentPrompts[5])
	}
	if strings.Contains(sentPrompts[5], "Detailed rubric line.") || len(sentPrompts[5]) >= len(sentPrompts[2])/2 {
		t.Fatalf("second identical review did not deduplicate rubric: len1=%d len2=%d", len(sentPrompts[2]), len(sentPrompts[5]))
	}
	// Completed review passes must not leave any active review/sidecar keys in convStore.
	convMu.Lock()
	activeCount := 0
	sidecarCount := 0
	for _, st := range convStore {
		if !st.archived {
			activeCount++
		}
		if st.sidecarBaseKey != "" {
			sidecarCount++
		}
	}
	convMu.Unlock()
	if activeCount != 1 || sidecarCount != 0 {
		t.Fatalf("expected exactly 1 active main head and 0 sidecar keys in convStore, got active=%d sidecar=%d", activeCount, sidecarCount)
	}
}

func TestBackgroundReviewQuoteDoesNotFalseTriggerAndStaleSidecarIsDiscarded(t *testing.T) {
	resetConversationTestState(t)
	// Ordinary user quote mentioning the marker must not trigger background review handling.
	if kind := detectHermesSidecar([]map[string]interface{}{
		{"role": "user", "content": "Why does Hermes send 'Review the conversation above and update the skill library.'?"},
	}); kind != sidecarNone {
		t.Fatalf("ordinary user quote must not trigger detectHermesSidecar, got %q", kind)
	}
	// Multi-message delta must not trigger background review handling.
	if detectHermesSidecar([]map[string]interface{}{
		{"role": "user", "content": "hi"},
		{"role": "user", "content": "Review the conversation above and update the skill library.\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."},
	}) != sidecarNone {
		t.Fatal("multi-message delta must not trigger detectHermesSidecar")
	}
	// Stale sidecar key after main thread advanced must be discarded instead of double-writing c_main.
	convPut("base", &convState{cid: "c_main", rid: "r_user_advanced", archived: true})
	convPut("sidecar_turn1", &convState{cid: "c_main", rid: "r_old_review", sidecarBaseKey: "base"})
	got, prefix := convTake([]string{"sidecar_turn1", "sidecar_turn2"})
	if got != nil || prefix != 0 {
		t.Fatalf("stale sidecar key must be discarded when baseKey advanced/archived, got %+v prefix=%d", got, prefix)
	}
	convMu.Lock()
	_, stillThere := convStore["sidecar_turn1"]
	convMu.Unlock()
	if stillThere {
		t.Fatal("stale sidecar key should have been removed from convStore")
	}
}

func TestUserMsg3WaitsForInFlightBackgroundReviewAndSupersedesOnTimeout(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "sidecar-wait")
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst = true, false
	rtMu.Unlock()
	oldWait := sidecarFlightWaitTimeout
	sidecarFlightWaitTimeout = 800 * time.Millisecond
	t.Cleanup(func() { sidecarFlightWaitTimeout = oldWait })

	var mu sync.Mutex
	var seq int
	var callsLog []string
	reviewStarted := make(chan struct{})
	releaseReview := make(chan struct{})

	stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
		mu.Lock()
		seq++
		n := seq
		cidIn, ridIn := st.cid, st.rid
		mu.Unlock()

		if strings.HasPrefix(prompt, "<hermes_sidecar") {
			close(reviewStarted)
			<-releaseReview
		}

		mu.Lock()
		if st.cid == "" {
			st.cid = fmt.Sprintf("c_sess_%d", n)
		}
		st.taskSession = true
		rid := fmt.Sprintf("r_%d", n)
		rcid := fmt.Sprintf("rc_%d", n)
		st.rid, st.rcid = rid, rcid
		st.turn++
		callsLog = append(callsLog, fmt.Sprintf("%d:%s:%s", n, cidIn, ridIn))
		mu.Unlock()

		return &StreamResult{Raw: conversationTestRawWithIDs(t, fmt.Sprintf("reply_%d", n), st.cid, rid, rcid)}, nil
	})

	tools := conversationTestTools()
	mc := Models["gemini-4-neon-task"]
	h1 := []map[string]interface{}{{"role": "user", "content": "UserMsg1"}}
	if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
		t.Fatal(err)
	}
	baseAfterRes1 := append(h1, map[string]interface{}{"role": "assistant", "content": "reply_1"})
	reviewPrompt := "Review the conversation above and update the skill library.\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
	rev1 := append(append([]map[string]interface{}{}, baseAfterRes1...),
		map[string]interface{}{"role": "user", "content": reviewPrompt},
	)

	revDone := make(chan error, 1)
	go func() {
		_, _, _, err := callGeminiConv(rev1, mc, tools, "auto", nil, nil)
		revDone <- err
	}()
	<-reviewStarted

	// Launch UserMsg2 while review is in-flight; finish review after 320ms (>250ms old timeout).
	userDone := make(chan error, 1)
	go func() {
		h2 := append(append([]map[string]interface{}{}, baseAfterRes1...),
			map[string]interface{}{"role": "user", "content": "UserMsg2"},
		)
		_, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil)
		userDone <- err
	}()
	time.Sleep(320 * time.Millisecond)
	close(releaseReview)

	if err := <-revDone; err != nil {
		t.Fatalf("review failed: %v", err)
	}
	if err := <-userDone; err != nil {
		t.Fatalf("UserMsg2 failed: %v", err)
	}

	mu.Lock()
	gotLog := append([]string(nil), callsLog...)
	mu.Unlock()
	// Call 1 fresh, Call 2 review chains onto c_sess_1/r_1, Call 3 UserMsg2 waits & chains onto c_sess_1/r_2.
	wantLog := []string{"1::", "2:c_sess_1:r_1", "3:c_sess_1:r_2"}
	if strings.Join(gotLog, ",") != strings.Join(wantLog, ",") {
		t.Fatalf("UserMsg2 should wait for in-flight review and share c_sess_1; got %v want %v", gotLog, wantLog)
	}
	// Also verify timeout-supersede path: when review exceeds sidecarFlightWaitTimeout,
	// UserMsg3 cold-starts and the late-completing review must NOT resurrect abandoned c_main.
	t.Run("timeout_supersedes_late_review", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "sidecar-supersede")
		rtMu.Lock()
		rtVal.MultiTurn, rtVal.AnonFirst = true, false
		rtMu.Unlock()
		oldWait2 := sidecarFlightWaitTimeout
		sidecarFlightWaitTimeout = 80 * time.Millisecond
		t.Cleanup(func() { sidecarFlightWaitTimeout = oldWait2 })

		var mu2 sync.Mutex
		var seq2 int
		rev2Started := make(chan struct{})
		rev2Release := make(chan struct{})
		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			mu2.Lock()
			seq2++
			n := seq2
			mu2.Unlock()
			if strings.HasPrefix(prompt, "<hermes_sidecar") {
				close(rev2Started)
				<-rev2Release
			}
			mu2.Lock()
			if st.cid == "" {
				st.cid = fmt.Sprintf("c_0123456789abcde%d", n)
			}
			st.taskSession = true
			rid, rcid := fmt.Sprintf("r_%d", n), fmt.Sprintf("rc_%d", n)
			st.rid, st.rcid = rid, rcid
			st.turn++
			mu2.Unlock()
			return &StreamResult{Raw: conversationTestRawWithIDs(t, fmt.Sprintf("r%d", n), st.cid, rid, rcid)}, nil
		})

		h1 := []map[string]interface{}{{"role": "user", "content": "U1"}}
		if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base := append(h1, map[string]interface{}{"role": "assistant", "content": "r1"})
		rev := append(append([]map[string]interface{}{}, base...),
			map[string]interface{}{"role": "user", "content": reviewPrompt},
		)
		revDone2 := make(chan error, 1)
		go func() {
			_, _, _, err := callGeminiConv(rev, mc, tools, "auto", nil, nil)
			revDone2 <- err
		}()
		<-rev2Started

		// UserMsg2 times out after 80ms, marks review superseded, and starts a fresh session.
		h2 := append(append([]map[string]interface{}{}, base...),
			map[string]interface{}{"role": "user", "content": "U2"},
		)
		if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		// Now let the superseded review finish.
		close(rev2Release)
		if err := <-revDone2; err != nil {
			t.Fatal(err)
		}

		convMu.Lock()
		activeCIDs := map[string]int{}
		for _, st := range convStore {
			if !st.archived {
				activeCIDs[st.cid]++
			}
		}
		convMu.Unlock()
		if len(activeCIDs) != 1 || activeCIDs["c_0123456789abcde1"] != 0 {
			t.Fatalf("superseded review must not resurrect abandoned c_main; activeCIDs=%v", activeCIDs)
		}
	})
}

func TestBackgroundReviewTurn2PostUpstreamFailureAndCancelCleanBaseKey(t *testing.T) {
	runCase := func(t *testing.T, cancelErr bool) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "sidecar-fail")
		rtMu.Lock()
		rtVal.MultiTurn, rtVal.AnonFirst = true, false
		rtMu.Unlock()
		var seq int
		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			seq++
			if st.cid == "" {
				st.cid = "c_0123456789abcdef"
				st.isLogin = true
				st.accountID = 1
			}
			st.preUpstream = false
			if seq == 3 {
				if cancelErr {
					return &StreamResult{}, context.Canceled
				}
				return &StreamResult{}, errors.New("upstream HTTP 500")
			}
			rid := fmt.Sprintf("r_%d", seq)
			rcid := fmt.Sprintf("rc_%d", seq)
			st.rid, st.rcid = rid, rcid
			st.turn++
			reply := "Res1"
			if seq == 2 {
				reply = "```tool_call\n{\"name\":\"skill_view\",\"arguments\":{\"name\":\"go\"}}\n```"
			}
			return &StreamResult{Raw: conversationTestRawWithIDs(t, reply, st.cid, rid, rcid)}, nil
		})

		tools := conversationTestTools()
		mc := Models["gemini-4-neon"]
		h1 := []map[string]interface{}{{"role": "user", "content": "UserMsg1"}}
		if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base := append(h1, map[string]interface{}{"role": "assistant", "content": "Res1"})
		rev1 := append(append([]map[string]interface{}{}, base...),
			map[string]interface{}{"role": "user", "content": "Review the conversation above and update the skill library.\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."},
		)
		_, calls, _, err := callGeminiConv(rev1, mc, tools, "auto", nil, nil)
		if err != nil || len(calls) != 1 {
			t.Fatalf("rev1 failed: calls=%+v err=%v", calls, err)
		}
		rev2 := append(append([]map[string]interface{}{}, rev1...),
			map[string]interface{}{"role": "assistant", "content": "", "tool_calls": conversationCallMaps(calls)},
			map[string]interface{}{"role": "tool", "name": "skill_view", "tool_call_id": calls[0].ID, "content": "ok"},
		)
		if _, _, _, err := callGeminiConv(rev2, mc, tools, "auto", nil, nil); err == nil {
			t.Fatal("expected rev2 to fail")
		}

		convMu.Lock()
		defer convMu.Unlock()
		for k, st := range convStore {
			if st.sidecarBaseKey != "" {
				t.Fatalf("leaked sidecar key %s in convStore: %+v", k, st)
			}
		}
		if cancelErr {
			if len(convStore) != 1 {
				t.Fatalf("expected 1 archived baseKey on cancel, got %d", len(convStore))
			}
			for _, st := range convStore {
				if !st.archived {
					t.Fatalf("baseKey must be archived on post-upstream cancel, got %+v", st)
				}
			}
		} else if len(convStore) != 0 {
			t.Fatalf("expected baseKey removed on ambiguous post-upstream failure, got %d entries", len(convStore))
		}
	}
	t.Run("post_upstream_500", func(t *testing.T) { runCase(t, false) })
	t.Run("post_upstream_cancel", func(t *testing.T) { runCase(t, true) })
}

func TestUserMsgWaitsAcrossRev1ToRev2HandoffAndSupersededPreUpstreamCleansUp(t *testing.T) {
	t.Run("waits_across_rev1_to_rev2_handoff", func(t *testing.T) {
		resetConversationTestState(t)
		oldWait := sidecarFlightWaitTimeout
		sidecarFlightWaitTimeout = 800 * time.Millisecond
		t.Cleanup(func() { sidecarFlightWaitTimeout = oldWait })

		// Seed rev1 in-flight on baseKey.
		f1 := &convFlight{cid: "c_main", done: make(chan struct{}), isSidecar: true}
		convMu.Lock()
		convInFlight["base"] = f1
		convMu.Unlock()

		gotCh := make(chan *convState, 1)
		go func() {
			got, _, _, rel := convTakeForCallWithSidecar([]string{"base", "user2"}, ModelConfig{}, context.Background(), nil, nil)
			rel()
			gotCh <- got
		}()
		time.Sleep(40 * time.Millisecond)

		// Atomically hand off from rev1 to rev2 in-flight on the same cid, updating baseKey to r_2.
		f2 := &convFlight{cid: "c_main", done: make(chan struct{}), isSidecar: true}
		convMu.Lock()
		convStore["base"] = &convState{cid: "c_main", rid: "r_2", updated: time.Now()}
		delete(convInFlight, "base")
		convInFlight["rev1"] = f2
		convMu.Unlock()
		close(f1.done)

		// Finish rev2 after 60ms, advancing baseKey to r_3.
		time.Sleep(60 * time.Millisecond)
		convMu.Lock()
		convStore["base"] = &convState{cid: "c_main", rid: "r_3", updated: time.Now()}
		delete(convInFlight, "rev1")
		convMu.Unlock()
		close(f2.done)

		got := <-gotCh
		if got == nil || got.cid != "c_main" || got.rid != "r_3" {
			t.Fatalf("UserMsg must loop to wait for rev2 and receive c_main/r_3, got %+v", got)
		}
	})

	t.Run("superseded_pre_upstream_failure_does_not_resurrect_c_main", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "sidecar-sup-pre")
		rtMu.Lock()
		rtVal.MultiTurn, rtVal.AnonFirst = true, false
		rtMu.Unlock()
		oldWait := sidecarFlightWaitTimeout
		sidecarFlightWaitTimeout = 80 * time.Millisecond
		t.Cleanup(func() { sidecarFlightWaitTimeout = oldWait })

		var mu sync.Mutex
		var seq int
		revStarted := make(chan struct{})
		revRelease := make(chan struct{})
		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			mu.Lock()
			seq++
			n := seq
			mu.Unlock()
			if strings.HasPrefix(prompt, "<hermes_sidecar") {
				close(revStarted)
				<-revRelease
				st.preUpstream = true
				return &StreamResult{}, errors.New("pre-upstream XSRF timeout")
			}
			mu.Lock()
			if st.cid == "" {
				st.cid = fmt.Sprintf("c_0123456789abcde%d", n)
			}
			st.taskSession = true
			rid, rcid := fmt.Sprintf("r_%d", n), fmt.Sprintf("rc_%d", n)
			st.rid, st.rcid = rid, rcid
			st.turn++
			mu.Unlock()
			return &StreamResult{Raw: conversationTestRawWithIDs(t, fmt.Sprintf("r%d", n), st.cid, rid, rcid)}, nil
		})

		tools := conversationTestTools()
		mc := Models["gemini-4-neon-task"]
		h1 := []map[string]interface{}{{"role": "user", "content": "U1"}}
		if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base := append(h1, map[string]interface{}{"role": "assistant", "content": "r1"})
		rev := append(append([]map[string]interface{}{}, base...),
			map[string]interface{}{"role": "user", "content": "Review the conversation above and update the skill library.\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."},
		)
		revDone := make(chan error, 1)
		go func() {
			_, _, _, err := callGeminiConv(rev, mc, tools, "auto", nil, nil)
			revDone <- err
		}()
		<-revStarted

		h2 := append(append([]map[string]interface{}{}, base...),
			map[string]interface{}{"role": "user", "content": "U2"},
		)
		if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		close(revRelease)
		if err := <-revDone; err == nil {
			t.Fatal("expected superseded review to fail")
		}

		convMu.Lock()
		defer convMu.Unlock()
		for k, st := range convStore {
			if st.cid == "c_0123456789abcde1" {
				t.Fatalf("superseded pre-upstream failure resurrected abandoned c_main under key %s: %+v", k, st)
			}
		}
	})
}

func TestIdleContinuationInjectsSandboxOverrideReminderOnce(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "idle-reminder")
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst = true, false
	rtMu.Unlock()

	var sentPrompts []string
	seq := 0
	failOncePreUpstream := true
	stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
		seq++
		sentPrompts = append(sentPrompts, prompt)
		if seq == 3 && failOncePreUpstream {
			failOncePreUpstream = false
			st.preUpstream = true
			return &StreamResult{}, errors.New("transient pre-upstream error")
		}
		if st.cid == "" {
			st.cid = "c_0123456789idle01"
		}
		st.taskSession = true
		rid, rcid := fmt.Sprintf("r_%d", seq), fmt.Sprintf("rc_%d", seq)
		st.rid, st.rcid = rid, rcid
		st.turn++
		return &StreamResult{Raw: conversationTestRawWithIDs(t, fmt.Sprintf("Res%d", seq), st.cid, rid, rcid)}, nil
	})

	tools := conversationTestTools()
	mc := Models["gemini-4-neon-task"]

	// Turn 1: fresh session.
	h1 := []map[string]interface{}{{"role": "user", "content": "Msg1"}}
	if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
		t.Fatal(err)
	}
	// Turn 2: immediate continuation (< 30m) must NOT include idle reminder.
	h2 := append(h1,
		map[string]interface{}{"role": "assistant", "content": "Res1"},
		map[string]interface{}{"role": "user", "content": "Msg2"},
	)
	if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err != nil {
		t.Fatal(err)
	}
	if sentPrompts[1] != "Msg2" {
		t.Fatalf("recent continuation should not include idle reminder, got %q", sentPrompts[1])
	}

	// Age the active head by 50 minutes (past 30m threshold).
	convMu.Lock()
	for _, st := range convStore {
		if !st.archived {
			st.updated = time.Now().Add(-50 * time.Minute)
		}
	}
	convMu.Unlock()

	// Turn 3a: preUpstream failure -> restores parent keeping original 50m-old updated timestamp.
	h3 := append(h2,
		map[string]interface{}{"role": "assistant", "content": "Res2"},
		map[string]interface{}{"role": "user", "content": "Msg3"},
	)
	if _, _, _, err := callGeminiConv(h3, mc, tools, "auto", nil, nil); err == nil {
		t.Fatal("expected simulated preUpstream error")
	}
	// Turn 3b: retry succeeds and MUST still inject idleToolResumeReminder.
	if _, _, _, err := callGeminiConv(h3, mc, tools, "auto", nil, nil); err != nil {
		t.Fatalf("Turn 3 retry failed: %v", err)
	}
	if !strings.Contains(sentPrompts[3], idleToolResumeReminder) || !strings.HasPrefix(sentPrompts[3], "Msg3\n\n") {
		t.Fatalf("idle >= 30m continuation must append idleToolResumeReminder, got %q", sentPrompts[3])
	}

	// Turn 4: immediate follow-up after idle recovery must NOT repeat idle reminder.
	h4 := append(h3,
		map[string]interface{}{"role": "assistant", "content": "Res4"},
		map[string]interface{}{"role": "user", "content": "Msg4"},
	)
	if _, _, _, err := callGeminiConv(h4, mc, tools, "auto", nil, nil); err != nil {
		t.Fatalf("Turn 4 failed: %v", err)
	}
	if sentPrompts[4] != "Msg4" {
		t.Fatalf("follow-up after idle recovery must not repeat idle reminder, got %q", sentPrompts[4])
	}
}

type chunkedTestBody struct {
	chunks [][]byte
	idx    int
	reads  int
	closed bool
}

func (b *chunkedTestBody) Read(p []byte) (int, error) {
	if b.closed || b.idx >= len(b.chunks) {
		return 0, io.EOF
	}
	b.reads++
	n := copy(p, b.chunks[b.idx])
	if n < len(b.chunks[b.idx]) {
		b.chunks[b.idx] = b.chunks[b.idx][n:]
	} else {
		b.idx++
	}
	return n, nil
}

func (b *chunkedTestBody) Close() error {
	b.closed = true
	return nil
}

func TestCallGeminiConvEarlyCutsFabricatedPostToolTurnAndProtectsCache(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "fab-cut-acct")
	bindAccountProxy(id, 99901202)
	acct := accountByID(id)
	xsrfMu.Lock()
	xsrfCache[xsrfKey(acct.Cookie, 0)] = xsrfEntry{token: "tok-ok", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

	mc := Models["gemini-3.5-flash-lite"]
	tools := conversationTestTools()
	const webCID = "c_0123456789abcdef"

	// Seed clean Turn 0 in convStore under the exact convScope so Turn 1 hits continuation with tool results.
	scope := convScopeKey(mc, tools, "auto", "thread-fab")
	h0 := []map[string]interface{}{{"role": "user", "content": "check logs"}}
	t0Calls := []ToolCall{{ID: "c0", Type: "function", Function: ToolCallFunction{Name: "read_file", Arguments: `{"path":"a.go"}`}}}
	t0Keys := convPrefixKeys(conversationMessagesWithReply(h0, "", t0Calls), scope, false)
	convPut(t0Keys[len(t0Keys)-1], &convState{
		cid:             webCID,
		rid:             "r_0",
		rcid:            "rc_0",
		turn:            1,
		cookie:          acct.Cookie,
		sapisid:         extractSAPISID(acct.Cookie),
		isLogin:         true,
		accountID:       id,
		proxyID:         99901202,
		proxyURL:        "http://upload-test.invalid",
		updated:         time.Now(),
		usedContextFile: true,
	})

	var sawPrompt string
	var bodyRef *chunkedTestBody
	frame1 := conversationTestRawWithIDs(t, "```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.go\"}}\n```", webCID, "r_1", "rc_1")
	frame2 := conversationTestRawWithIDs(t, "```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.go\"}}\n```\n\n[Tool result for read_file]: fake output", webCID, "r_1", "rc_1")
	frame3 := conversationTestRawWithIDs(t, "```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.go\"}}\n```\n\n[Tool result for read_file]: fake output\nOH!! fake CoT\n假报告", webCID, "r_1", "rc_1")

	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		raw, _ := io.ReadAll(r.Body)
		if strings.Contains(r.URL.Path, "StreamGenerate") {
			vals, _ := url.ParseQuery(string(raw))
			sawPrompt = vals.Get("f.req")
			bodyRef = &chunkedTestBody{
				chunks: [][]byte{[]byte(frame1 + "\n"), []byte(frame2 + "\n"), []byte(frame3 + "\n")},
			}
			return &http.Response{
				StatusCode: 200,
				Header:     make(http.Header),
				Body:       bodyRef,
				Request:    r,
			}, nil
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(")]}'\n[]")), Request: r}, nil
	})
	rtMu.Lock()
	prevRT := rtVal
	rtVal.RetryAttempts = 1
	rtVal.AutoDeleteConversation = false
	rtMu.Unlock()
	t.Cleanup(func() {
		rtMu.Lock()
		rtVal = prevRT
		rtMu.Unlock()
	})

	h1 := append(append([]map[string]interface{}{}, h0...),
		map[string]interface{}{"role": "assistant", "content": "", "tool_calls": conversationCallMaps(t0Calls)},
		map[string]interface{}{"role": "tool", "name": "read_file", "tool_call_id": "c0", "content": "real output"},
	)
	var clientOut strings.Builder
	gate := newToolFenceGate(func(s string) { clientOut.WriteString(s) })
	text, calls, res, err := callGeminiConv(h1, mc, tools, "auto", gate.Push, nil, conversationOptions{requestScope: "thread-fab"})
	if err != nil {
		t.Fatalf("expected early-cut fabricated turn to succeed cleanly, got %v", err)
	}
	if strings.Contains(sawPrompt, "[Tool result") || strings.Contains(sawPrompt, "never simulate") {
		t.Fatalf("tool continuation prompt must not contain negative priming literals, got %q", sawPrompt)
	}
	var outerFReq []interface{}
	if err := json.Unmarshal([]byte(sawPrompt), &outerFReq); err != nil || len(outerFReq) < 2 {
		t.Fatalf("failed to decode outer f.req: %v (%q)", err, sawPrompt)
	}
	var innerFReq []interface{}
	if err := json.Unmarshal([]byte(outerFReq[1].(string)), &innerFReq); err != nil || len(innerFReq) == 0 {
		t.Fatalf("failed to decode inner f.req: %v", err)
	}
	sentContPrompt := innerFReq[0].([]interface{})[0].(string)
	if !strings.Contains(sentContPrompt, `<ToolOutput tool="read_file">real output</ToolOutput>`) {
		t.Fatalf("tool continuation prompt should use <ToolOutput>, got %q", sentContPrompt)
	}
	if res == nil || !res.FabricatedTurnCut {
		t.Fatalf("expected FabricatedTurnCut=true, got %+v", res)
	}
	if bodyRef == nil || bodyRef.reads >= 3 || !bodyRef.closed {
		t.Fatalf("expected upstream stream to abort before reading frame3, reads=%d closed=%v", bodyRef.reads, bodyRef.closed)
	}
	if text != "" || clientOut.String() != "" {
		t.Fatalf("fabricated turn text must not leak: text=%q streamed=%q", text, clientOut.String())
	}
	if len(calls) != 1 || calls[0].Function.Name != "read_file" || !strings.Contains(calls[0].Function.Arguments, "b.go") {
		t.Fatalf("expected 1 real tool call for b.go, got %+v", calls)
	}

	// Verify Turn 0 parent is archived (clean anchor for future branch) and poisoned Turn 1 head is NOT cached.
	t1Keys := convPrefixKeys(conversationMessagesWithReply(h1, text, calls), scope, false)
	convMu.Lock()
	p0 := convStore[t0Keys[len(t0Keys)-1]]
	p1 := convStore[t1Keys[len(t1Keys)-1]]
	convMu.Unlock()
	if p0 == nil || !p0.archived {
		t.Fatalf("expected clean Turn 0 parent to be archived, got %+v", p0)
	}
	if p1 != nil {
		t.Fatalf("poisoned Turn 1 head must NOT be cached in convStore, got %+v", p1)
	}

	// Normal Turn 1 without prior message.txt upload must NOT append convToolContinueReminder.
	scopeNormal := convScopeKey(mc, tools, "auto", "thread-normal")
	normalKeys := convPrefixKeys(conversationMessagesWithReply(h0, "", t0Calls), scopeNormal, false)
	convPut(normalKeys[len(normalKeys)-1], &convState{
		cid:             "c_fedcba9876543210",
		rid:             "r_0",
		rcid:            "rc_0",
		turn:            1,
		cookie:          acct.Cookie,
		sapisid:         extractSAPISID(acct.Cookie),
		isLogin:         true,
		accountID:       id,
		proxyID:         99901202,
		proxyURL:        "http://upload-test.invalid",
		updated:         time.Now(),
		usedContextFile: false,
	})
	sawPrompt = ""
	if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil, conversationOptions{requestScope: "thread-normal"}); err != nil {
		t.Fatalf("normal Turn 1 failed: %v", err)
	}
	if strings.Contains(sawPrompt, "[Tool result") || strings.Contains(sawPrompt, "never simulate") {
		t.Fatalf("normal Turn 1 must not contain negative priming literals, got %q", sawPrompt)
	}
	if strings.Contains(toolFormatReminder, "[Tool result") || strings.Contains(toolFormatReminder, "<SYSTEM_MESSAGE>") {
		t.Fatalf("toolFormatReminder must not contain negative literal priming list: %q", toolFormatReminder)
	}
}

func TestCallGeminiConvMatchesHermesExpandedAndRoutedToolCallBatches(t *testing.T) {
	hermesTools := []map[string]interface{}{
		{"type": "function", "function": map[string]interface{}{"name": "read_file", "parameters": map[string]interface{}{"type": "object"}}},
		{"type": "function", "function": map[string]interface{}{"name": "tool_call", "parameters": map[string]interface{}{"type": "object"}}},
	}

	t.Run("expand_local_tool_batches splits multi-entry tool_call with new child ID", func(t *testing.T) {
		resetConversationTestState(t)
		var turns []int
		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			turns = append(turns, st.turn)
			switch len(turns) {
			case 1:
				st.cid, st.rid, st.rcid = "c_0123456789abcdef", "r_1", "rc_1"
				st.turn = 1
				raw := "```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"README.md\"}}\n```\n" +
					"```tool_call\n{\"name\":\"tool_call\",\"arguments\":{\"calls\":[{\"name\":\"session_search\",\"arguments\":{\"around_message_id\":57035,\"session_id\":\"s1\",\"window\":6}},{\"name\":\"session_search\",\"arguments\":{\"around_message_id\":57245,\"session_id\":\"s2\",\"window\":3}}]}}\n```"
				return &StreamResult{Raw: conversationTestRawWithIDs(t, raw, st.cid, st.rid, st.rcid)}, nil
			case 2:
				if st.cid != "c_0123456789abcdef" || st.turn != 1 {
					t.Fatalf("expected warm continuation on c_0123456789abcdef turn=1, got cid=%q turn=%d", st.cid, st.turn)
				}
				st.rid, st.rcid = "r_2", "rc_2"
				st.turn = 2
				return &StreamResult{Raw: conversationTestRawWithIDs(t, "final answer", st.cid, st.rid, st.rcid)}, nil
			default:
				t.Fatalf("unexpected upstream turn %d", len(turns))
				return nil, nil
			}
		})

		mc := Models["gemini-3.5-flash-lite"]
		h1 := []map[string]interface{}{{"role": "user", "content": "check hull replication"}}
		_, calls, _, err := callGeminiConv(h1, mc, hermesTools, "auto", nil, nil)
		if err != nil {
			t.Fatalf("turn 0 failed: %v", err)
		}
		if len(calls) != 2 || calls[0].Function.Name != "read_file" || calls[1].Function.Name != "tool_call" {
			t.Fatalf("unexpected turn 0 calls: %+v", calls)
		}

		// Simulate Hermes expand_local_tool_batches: split calls[1] into two single-entry tool_call items
		// and mint a brand-new 12-hex call_id for the second entry.
		replayedCalls := []interface{}{
			conversationTestCall(calls[0].ID, "read_file", `{"path":"README.md"}`),
			conversationTestCall(calls[1].ID, "tool_call", `{"calls": [{"name": "session_search", "arguments": {"around_message_id": 57035, "session_id": "s1", "window": 6}}]}`),
			conversationTestCall("call_cb155c8b46fc", "tool_call", `{"calls": [{"name": "session_search", "arguments": {"around_message_id": 57245, "session_id": "s2", "window": 3}}]}`),
		}
		h2 := []map[string]interface{}{
			{"role": "user", "content": "check hull replication"},
			{"role": "assistant", "content": "", "tool_calls": replayedCalls},
			{"role": "tool", "tool_call_id": calls[0].ID, "name": "read_file", "content": "readme body"},
			{"role": "tool", "tool_call_id": calls[1].ID, "name": "session_search", "content": "scroll 1"},
			{"role": "tool", "tool_call_id": "call_cb155c8b46fc", "name": "session_search", "content": "scroll 2"},
		}
		text, _, _, err := callGeminiConv(h2, mc, hermesTools, "auto", nil, nil)
		if err != nil {
			t.Fatalf("turn 1 failed: %v", err)
		}
		if text != "final answer" || len(turns) != 2 || turns[0] != 0 || turns[1] != 1 {
			t.Fatalf("expected seamless turn=1 continuation, text=%q turns=%v", text, turns)
		}
	})

	t.Run("_route_deferred_call wraps direct deferred tool into tool_call envelope", func(t *testing.T) {
		resetConversationTestState(t)
		var turns []int
		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			turns = append(turns, st.turn)
			if len(turns) == 1 {
				st.cid, st.rid, st.rcid = "c_1111222233334444", "r_1", "rc_1"
				st.turn = 1
				raw := "```tool_call\n{\"name\":\"session_search\",\"arguments\":{\"query\":\"hull\"}}\n```"
				return &StreamResult{Raw: conversationTestRawWithIDs(t, raw, st.cid, st.rid, st.rcid)}, nil
			}
			st.rid, st.rcid = "r_2", "rc_2"
			st.turn = 2
			return &StreamResult{Raw: conversationTestRawWithIDs(t, "routed ok", st.cid, st.rid, st.rcid)}, nil
		})

		mc := Models["gemini-3.5-flash-lite"]
		h1 := []map[string]interface{}{{"role": "user", "content": "search hull"}}
		_, calls, _, err := callGeminiConv(h1, mc, hermesTools, "auto", nil, nil)
		if err != nil || len(calls) != 1 {
			t.Fatalf("turn 0 failed: calls=%+v err=%v", calls, err)
		}
		h2 := []map[string]interface{}{
			{"role": "user", "content": "search hull"},
			{"role": "assistant", "content": "", "tool_calls": []interface{}{
				conversationTestCall(calls[0].ID, "tool_call", `{"calls":[{"name":"session_search","arguments":{"query":"hull"}}]}`),
			}},
			{"role": "tool", "tool_call_id": calls[0].ID, "name": "session_search", "content": "hits"},
		}
		text, _, _, err := callGeminiConv(h2, mc, hermesTools, "auto", nil, nil)
		if err != nil || text != "routed ok" || len(turns) != 2 || turns[1] != 1 {
			t.Fatalf("expected routed deferred call continuation hit, text=%q turns=%v err=%v", text, turns, err)
		}
	})

	t.Run("distinct inner arguments or declared tool IDs still diverge", func(t *testing.T) {
		declared := declaredToolNameSet(hermesTools)
		base := []map[string]interface{}{
			{"role": "assistant", "content": "", "tool_calls": []interface{}{
				conversationTestCall("call_a", "read_file", `{"path":"a"}`),
				conversationTestCall("call_b", "tool_call", `{"calls":[{"name":"session_search","arguments":{"q":"1"}}]}`),
			}},
		}
		diffArg := []map[string]interface{}{
			{"role": "assistant", "content": "", "tool_calls": []interface{}{
				conversationTestCall("call_a", "read_file", `{"path":"a"}`),
				conversationTestCall("call_b", "tool_call", `{"calls":[{"name":"session_search","arguments":{"q":"2"}}]}`),
			}},
		}
		diffDeclaredID := []map[string]interface{}{
			{"role": "assistant", "content": "", "tool_calls": []interface{}{
				conversationTestCall("call_OTHER", "read_file", `{"path":"a"}`),
				conversationTestCall("call_b", "tool_call", `{"calls":[{"name":"session_search","arguments":{"q":"1"}}]}`),
			}},
		}
		kBase := convPrefixKeysWithTools(base, "s", false, declared)[0]
		if kBase == convPrefixKeysWithTools(diffArg, "s", false, declared)[0] {
			t.Fatal("different inner tool_call arguments must produce different prefix keys")
		}
		if kBase == convPrefixKeysWithTools(diffDeclaredID, "s", false, declared)[0] {
			t.Fatal("different declared tool IDs must still produce different prefix keys")
		}
	})
}
