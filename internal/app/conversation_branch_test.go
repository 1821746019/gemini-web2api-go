package app

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestGeminiMultiTurnBranchesFromOldWebReply(t *testing.T) {
	resetConversationTestState(t)
	cookie := seedConversationTestLogin(t, "web-branch-test")
	var events []string
	var branchCalls int
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Cookie") != cookie {
			t.Error("branch, history and generation must use the original account")
		}
		form, err := readConversationTestForm(r)
		if err != nil {
			return nil, err
		}
		var body string
		switch rpc := r.URL.Query().Get("rpcids"); rpc {
		case "KDNZr":
			branchCalls++
			var envelope [][][]any
			if err := json.Unmarshal([]byte(form.Get("f.req")), &envelope); err != nil {
				return nil, err
			}
			var args []string
			if err := json.Unmarshal([]byte(envelope[0][0][1].(string)), &args); err != nil {
				return nil, err
			}
			if !reflect.DeepEqual(args, []string{"c_source", "r_first"}) || envelope[0][0][3] != "generic" || r.URL.Query().Get("source-path") != "/app/source" {
				t.Errorf("branch RPC did not target the exact old web reply: %v query=%s", args, r.URL.RawQuery)
			}
			events = append(events, "branch:"+strings.Join(args, "/"))
			data := make([]any, 18)
			data[0], data[1], data[17] = "c_child", "Branch", []any{"r_cloned", "c_source", "r_first", "title"}
			body = conversationTestRPC(t, rpc, []any{data})
		case "hNvQHb":
			if !strings.Contains(form.Get("f.req"), "c_child") {
				t.Error("must read the cloned reply in the newly created chat")
			}
			events = append(events, "read:c_child")
			turn := []any{[]any{"c_child", "r_cloned"}, nil, nil, []any{[]any{[]any{"rc_cloned"}}, nil, nil, "rc_cloned"}}
			body = conversationTestRPC(t, rpc, []any{[]any{turn}})
		default:
			if !strings.HasSuffix(r.URL.Path, "/StreamGenerate") {
				return nil, fmt.Errorf("unexpected endpoint: %s", r.URL.Path)
			}
			inner, err := decodeConversationTestMessage(form)
			if err != nil {
				return nil, err
			}
			prompt := inner[0].([]any)[0].(string)
			ids := inner[2].([]any)
			events = append(events, fmt.Sprintf("send:%s/%s/%s:%s", ids[0], ids[1], ids[2], prompt))
			switch prompt {
			case "original":
				body = conversationTestRawWithIDs(t, "answer one", "c_source", "r_first", "rc_first")
			case "discarded turn":
				body = conversationTestRawWithIDs(t, "answer two", "c_source", "r_second", "rc_second")
			case "new branch question":
				body = conversationTestRawWithIDs(t, "answer branch", "c_child", "r_branch", "rc_branch")
			case "follow the child":
				body = conversationTestRawWithIDs(t, "child follow-up", "c_child", "r_child", "rc_child")
			case "follow the original":
				body = conversationTestRawWithIDs(t, "original follow-up", "c_source", "r_source", "rc_source")
			default:
				body = conversationTestRaw(t, "full history replayed")
			}
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst, rtVal.RetryAttempts = true, false, 1
	rtMu.Unlock()
	msg := func(role, text string) map[string]any { return map[string]any{"role": role, "content": text} }
	mc := Models["gemini-3.5-flash-lite"]
	run := func(history ...map[string]any) {
		t.Helper()
		if _, _, _, err := callGeminiConv(history, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
	}
	first := []map[string]any{msg("user", "original"), msg("assistant", "answer one")}
	discarded := []map[string]any{msg("user", "discarded turn"), msg("assistant", "answer two")}
	child := []map[string]any{msg("user", "new branch question"), msg("assistant", "answer branch")}
	run(first[0])
	run(append(first, discarded[0])...)
	run(append(first, child[0])...)
	run(append(append(first, child...), msg("user", "follow the child"))...)
	run(append(append(first, discarded...), msg("user", "follow the original"))...)
	want := []string{
		"send://:original",
		"send:c_source/r_first/rc_first:discarded turn",
		"branch:c_source/r_first", "read:c_child",
		"send:c_child/r_cloned/rc_cloned:new branch question",
		"send:c_child/r_branch/rc_branch:follow the child",
		"send:c_source/r_second/rc_second:follow the original",
	}
	if branchCalls != 1 || !reflect.DeepEqual(events, want) {
		t.Errorf("expected independent append paths with no historical replay; got %q, want %q", events, want)
	}
}

func TestDecodeWebBranchChecksProvenance(t *testing.T) {
	for _, field := range []int{16, 17} {
		t.Run(fmt.Sprint(field), func(t *testing.T) {
			m := make([]any, 18)
			m[0], m[field] = "c_child", []any{"r_cloned", "c_source", "r_old", "title"}
			envelope := func() string { return conversationTestRPC(t, "KDNZr", []any{m}) }
			if cid, rid, err := decodeWebBranch(envelope(), "c_source", "r_old"); err != nil || cid != "c_child" || rid != "r_cloned" {
				t.Fatalf("valid branch: cid=%q rid=%q err=%v", cid, rid, err)
			}
			if _, _, err := decodeWebBranch(envelope(), "c_source", "r_wrong"); err == nil {
				t.Fatal("branch must not accept different source reply")
			}
			m[0] = "c_source"
			if _, _, err := decodeWebBranch(envelope(), "c_source", "r_old"); err == nil {
				t.Fatal("branch must not accept the original conversation")
			}
		})
	}
}

func readConversationTestForm(r *http.Request) (url.Values, error) {
	data, err := io.ReadAll(r.Body)
	if err != nil {
		return nil, err
	}
	return url.ParseQuery(string(data))
}

func decodeConversationTestMessage(form url.Values) ([]any, error) {
	var outer []json.RawMessage
	if err := json.Unmarshal([]byte(form.Get("f.req")), &outer); err != nil {
		return nil, err
	}
	var encoded string
	if err := json.Unmarshal(outer[1], &encoded); err != nil {
		return nil, err
	}
	var inner []any
	err := json.Unmarshal([]byte(encoded), &inner)
	return inner, err
}

func conversationTestRPC(t *testing.T, rpc string, payload any) string {
	t.Helper()
	data, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	frame, err := json.Marshal([][]any{{"wrb.fr", rpc, string(data), nil, nil, nil, "generic"}})
	if err != nil {
		t.Fatal(err)
	}
	return ")]}'\n" + fmt.Sprintf("%d\n%s\n", len(frame), frame)
}

func conversationTestRawWithIDs(t *testing.T, text, cid, rid, rcid string) string {
	t.Helper()
	raw := conversationTestRaw(t, text)
	return strings.NewReplacer("c_test", cid, "r_test", rid, "rc_test", rcid).Replace(raw)
}

func TestArchivedConversationRequiresTheOriginalEnabledAccountAndRoute(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "branch-no-longer-usable")
	req := &convState{cid: "c_source", rid: "r_first", turn: 1, isLogin: true, accountID: id, archived: true}
	calls := 0
	proxy := withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		calls++
		return nil, fmt.Errorf("must not make an upstream request: %s", r.URL.Path)
	})
	mc := Models["gemini-3.5-flash-lite"]
	if _, err := streamGenerateConv("new question", mc, req, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "原出口") {
		t.Errorf("a branch must not switch its original egress: %v", err)
	}
	if err := accountSetStatus(id, "disabled"); err != nil {
		t.Fatal(err)
	}
	req.proxyID, req.proxyURL = 99901202, proxy
	if _, err := streamGenerateConv("new question", mc, req, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "账号已停用") {
		t.Errorf("a branch must not use a disabled account from a cached snapshot: %v", err)
	}
	if calls != 0 {
		t.Fatalf("unusable anchor sent %d upstream requests", calls)
	}
}

func TestBranchedHydrogenOmitsSlot49WhileNeonKeepsIt(t *testing.T) {
	for _, tc := range []struct {
		name       string
		model      string
		wantSlot49 bool
	}{
		{"hydrogen-branched-omits-slot49", "gemini-4-hydrogen", false},
		{"neon-branched-keeps-slot49", "gemini-4-neon", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetConversationTestState(t)
			cookie := seedConversationTestLogin(t, "slot49-"+tc.name)
			tierMu.Lock()
			tierCache[xsrfKey(cookie, 0)] = tierEntry{tier: 2, fetched: time.Now(), ttl: time.Hour}
			tierMu.Unlock()
			var gotSlot49 any
			var seen bool
			withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
				form, err := readConversationTestForm(r)
				if err != nil {
					return nil, err
				}
				var body string
				switch rpc := r.URL.Query().Get("rpcids"); rpc {
				case "KDNZr":
					data := make([]any, 18)
					data[0], data[1], data[17] = "c_child", "Branch", []any{"r_cloned", "c_source", "r_first", "title"}
					body = conversationTestRPC(t, rpc, []any{data})
				case "hNvQHb":
					turn := []any{[]any{"c_child", "r_cloned"}, nil, nil, []any{[]any{[]any{"rc_cloned"}}, nil, nil, "rc_cloned"}}
					body = conversationTestRPC(t, rpc, []any{[]any{turn}})
				default:
					inner, err := decodeConversationTestMessage(form)
					if err != nil {
						return nil, err
					}
					prompt := inner[0].([]any)[0].(string)
					switch prompt {
					case "turn one":
						body = conversationTestRawWithIDs(t, "reply one", "c_source", "r_first", "rc_first")
					case "turn two":
						body = conversationTestRawWithIDs(t, "reply two", "c_source", "r_second", "rc_second")
					default:
						gotSlot49 = inner[49]
						seen = true
						body = conversationTestRawWithIDs(t, "branch reply", "c_child", "r_branch", "rc_branch")
					}
				}
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
			})
			rtMu.Lock()
			rtVal.MultiTurn, rtVal.AnonFirst, rtVal.RetryAttempts = true, false, 1
			rtMu.Unlock()
			msg := func(role, text string) map[string]any { return map[string]any{"role": role, "content": text} }
			mc := Models[tc.model]
			t1 := []map[string]any{msg("user", "turn one"), msg("assistant", "reply one")}
			if _, _, _, err := callGeminiConv([]map[string]any{t1[0]}, mc, nil, nil, nil, nil); err != nil {
				t.Fatal(err)
			}
			if _, _, _, err := callGeminiConv(append(t1, msg("user", "turn two")), mc, nil, nil, nil, nil); err != nil {
				t.Fatal(err)
			}
			if _, _, _, err := callGeminiConv(append(t1, msg("user", "branch turn")), mc, nil, nil, nil, nil); err != nil {
				t.Fatal(err)
			}
			if !seen {
				t.Fatal("branch turn did not reach StreamGenerate")
			}
			if tc.wantSlot49 && gotSlot49 != float64(40) {
				t.Fatalf("expected inner[49]=40 for %s, got %v", tc.model, gotSlot49)
			}
			if !tc.wantSlot49 && gotSlot49 != nil {
				t.Fatalf("expected inner[49]=nil for %s, got %v", tc.model, gotSlot49)
			}
		})
	}
}

func TestConvSweepAutoDeletesOnlyOrphanExpiredConvs(t *testing.T) {
	resetConversationTestState(t)
	prev := scheduleConvDelete
	defer func() { scheduleConvDelete = prev }()
	var deleted []string
	scheduleConvDelete = func(st convState) {
		deleted = append(deleted, st.cid)
	}
	rtMu.Lock()
	rtVal.AutoDeleteConversation = true
	rtMu.Unlock()

	old := time.Now().Add(-convTTL - time.Minute)
	fresh := time.Now()
	convMu.Lock()
	convStore["expired_orphan"] = &convState{cid: "c_orphan", isLogin: true, updated: old}
	convStore["expired_anchor"] = &convState{cid: "c_shared", isLogin: true, archived: true, updated: old}
	convStore["live_head"] = &convState{cid: "c_shared", isLogin: true, updated: fresh}
	convStore["expired_anon"] = &convState{cid: "c_anon", isLogin: false, updated: old}
	convMu.Unlock()

	convSweep()
	if !reflect.DeepEqual(deleted, []string{"c_orphan"}) {
		t.Fatalf("expected only c_orphan deleted, got %v", deleted)
	}
}
