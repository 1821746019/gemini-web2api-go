package app

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestGeminiMultiTurnUploadsOnlyNewImages(t *testing.T) {
	resetConversationTestState(t)
	cookie := seedConversationTestLogin(t, "conversation-images")

	var uploads, prompts, anchors []string
	var refsPerTurn []int
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Cookie") != cookie {
			t.Errorf("%s did not use the same signed-in account", r.URL.Path)
		}
		data, err := io.ReadAll(r.Body)
		if err != nil {
			return nil, err
		}
		headers := make(http.Header)
		var body string
		switch r.Header.Get("X-Goog-Upload-Command") {
		case "start":
			headers.Set("X-Goog-Upload-Url", "https://push.clients6.google.com/upload/test-session")
		case "upload, finalize":
			uploads = append(uploads, string(data))
			body = fmt.Sprintf("/contrib_service/ttl_1d/test-image-%d", len(uploads))
		default:
			if !strings.HasSuffix(r.URL.Path, "/StreamGenerate") {
				return nil, fmt.Errorf("unexpected endpoint: %s", r.URL.Path)
			}
			form, err := url.ParseQuery(string(data))
			if err != nil {
				return nil, err
			}
			var outer []json.RawMessage
			if err := json.Unmarshal([]byte(form.Get("f.req")), &outer); err != nil {
				return nil, err
			}
			var encoded string
			if err := json.Unmarshal(outer[1], &encoded); err != nil {
				return nil, err
			}
			var inner []any
			if err := json.Unmarshal([]byte(encoded), &inner); err != nil {
				return nil, err
			}
			message := inner[0].([]any)
			anchor := inner[2].([]any)
			prompts = append(prompts, message[0].(string))
			anchors = append(anchors, anchor[0].(string))
			refs, _ := message[3].([]any)
			refsPerTurn = append(refsPerTurn, len(refs))
			body = conversationTestRaw(t, fmt.Sprintf("image-answer-%d", len(prompts)))
		}
		return &http.Response{StatusCode: 200, Header: headers, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst = true, false
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	textPart := func(text string) map[string]any { return map[string]any{"text": text} }
	imagePart := func(data string) map[string]any {
		return map[string]any{"inlineData": map[string]string{"mimeType": "image/png", "data": data}}
	}
	turn := func(role string, parts ...map[string]any) map[string]any {
		return map[string]any{"role": role, "parts": parts}
	}
	var contents []map[string]any
	call := func(action string) {
		t.Helper()
		body, err := json.Marshal(map[string]any{"contents": contents})
		if err != nil {
			t.Fatal(err)
		}
		r := httptest.NewRequest("POST", "/v1beta/models/gemini-3.5-flash-lite:"+action, bytes.NewReader(body))
		w := httptest.NewRecorder()
		handleGeminiModelItem(w, r)
		if w.Code != 200 {
			t.Fatalf("%s: status=%d body=%s", action, w.Code, w.Body.String())
		}
	}
	contents = append(contents, turn("user", textPart("original question")))
	call("generateContent")
	contents = append(contents, turn("model", textPart("image-answer-1")), turn("user", textPart("new screenshot"), imagePart("iVBORw0KGgpB")))
	call("streamGenerateContent?alt=sse")
	contents = append(contents, turn("model", textPart("image-answer-2")), turn("user", textPart("text follow-up")))
	call("generateContent")
	contents = append(contents, turn("model", textPart("image-answer-3")), turn("user", imagePart("iVBORw0KGgpC")))
	call("generateContent")

	if fmt.Sprint(anchors) != "[ c_test c_test c_test]" {
		t.Errorf("image and text turns must reuse the same web conversation, got anchors %q", anchors)
	}
	if fmt.Sprint(refsPerTurn) != "[0 1 0 1]" || len(uploads) != 2 || !strings.HasSuffix(uploads[0], "A") || !strings.HasSuffix(uploads[1], "B") {
		t.Errorf("expected only the two new images, one upload per image; refs=%v uploads=%q", refsPerTurn, uploads)
	}
	if !strings.Contains(prompts[1], "new screenshot") || prompts[2] != "text follow-up" || strings.Contains(strings.Join(prompts[1:], " "), "original question") {
		t.Errorf("full history was replayed instead of just the delta: %q", prompts)
	}
	// A change to a historical image must invalidate the prefix, even if all text matches.
	contents[2] = turn("user", textPart("new screenshot"), imagePart("iVBORw0KGgpD"))
	call("generateContent")
	if anchors[4] != "" || refsPerTurn[4] != 2 || !strings.Contains(prompts[4], "new screenshot") {
		t.Errorf("edited image should not match the old history: %q refs=%v prompt=%q", anchors, refsPerTurn, prompts[4])
	}
}

func seedConversationTestLogin(t *testing.T, label string) string {
	t.Helper()
	id := addTestAccount(t, label)
	cookie := accountByID(id).Cookie
	key := xsrfKey(cookie, 0)
	xsrfMu.Lock()
	xsrfCache[key] = xsrfEntry{token: "test-xsrf", pushID: "test-push", pctx: "test-pctx", fetched: time.Now()}
	xsrfMu.Unlock()
	tierMu.Lock()
	tierCache[key] = tierEntry{tier: 1, fetched: time.Now(), ttl: time.Hour}
	tierMu.Unlock()
	t.Cleanup(func() {
		invalidateXSRF(cookie)
		tierMu.Lock()
		delete(tierCache, key)
		tierMu.Unlock()
	})

	return cookie
}
