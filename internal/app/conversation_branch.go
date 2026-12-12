package app

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"regexp"
	"strings"
	"time"
)

const branchConversationRPC = "KDNZr"

var errBranchXSRF = errors.New("branch xsrf rejected")

var webConversationID = regexp.MustCompile(`^c_[a-zA-Z0-9_-]+$`)

// Branch in new chat clones history through the selected reply, assigning both
// a new conversation ID and a new ID for the last copied turn. The original
// chat is unchanged. Captured from Gemini Web's response menu.
func branchWebConversation(source *convState, xsrf, proxyURL string) (convState, error) {
	args, _ := json.Marshal([]string{source.cid, source.rid})
	request, _ := json.Marshal([][][]any{{{branchConversationRPC, string(args), nil, "generic"}}})
	form := url.Values{"f.req": {string(request)}, "at": {xsrf}}
	query := url.Values{
		"rpcids": {branchConversationRPC}, "source-path": {"/app/" + strings.TrimPrefix(source.cid, "c_")},
		"bl": {currentBL(proxyURL)}, "hl": {"en"}, "rt": {"c"}, "_reqid": {fmt.Sprint(time.Now().UnixNano() % 1000000)},
	}
	headers := buildGeminiHeaders(source.cookie, source.sapisid, "")
	setAuthUserHeaders(headers, source.authuser)
	delete(headers, "x-goog-ext-525001261-jspb")
	endpoint := geminiBase(source.authuser) + "/_/BardChatUi/data/batchexecute?" + query.Encode()
	status, _, body, err := uploadPost(endpoint, headers, []byte(form.Encode()), proxyURL)
	if err != nil {
		return convState{}, fmt.Errorf("网页分支请求失败: %w", err)
	}
	if status == 400 && isXSRFError(string(body)) {
		return convState{}, fmt.Errorf("%w: 网页分支返回 HTTP 400", errBranchXSRF)
	}
	if status != 200 {
		return convState{}, fmt.Errorf("网页分支返回 HTTP %d", status)
	}

	cid, rid, err := decodeWebBranch(string(body), source.cid, source.rid)
	if err != nil {
		return convState{}, err
	}
	// Branch metadata does not carry the candidate ID (RCID). Load the copied
	// turn, rather than reusing the original reply ID or its continuation token.
	history, err := pollHistoryRaw(cid, source.cookie, source.sapisid, xsrf, proxyURL, source.authuser)
	if err != nil {
		return convState{}, fmt.Errorf("读取网页分支历史失败: %w", err)
	}
	rcid := webBranchCandidate(history, cid, rid)
	if rcid == "" {
		return convState{}, fmt.Errorf("网页分支未找到已复制轮次的回复候选")
	}
	child := *source
	child.cid, child.rid, child.rcid, child.tok26 = cid, rid, rcid, ""
	child.archived = false
	child.branched = true
	return child, nil
}

func decodeWebBranch(body, sourceCID, sourceRID string) (string, string, error) {
	payload := webRPCPayload(body, branchConversationRPC)
	metadata := webRPCList(payload, 0)
	cid := webRPCString(metadata, 0)
	// The web Chat and proxy-generated conversations returned different field
	// positions. In either case require the exact source conversation and turn.
	if webConversationID.MatchString(cid) && cid != sourceCID {
		for _, index := range []int{16, 17} {
			provenance := webRPCList(metadata, index)
			rid := webRPCString(provenance, 0)
			if strings.HasPrefix(rid, "r_") && webRPCString(provenance, 1) == sourceCID && webRPCString(provenance, 2) == sourceRID {
				return cid, rid, nil
			}
		}
	}
	return "", "", fmt.Errorf("网页分支未返回与原会话轮次对应的独立会话")
}

func webBranchCandidate(body, cid, rid string) string {
	for _, raw := range webRPCList(webRPCPayload(body, "hNvQHb"), 0) {
		row, _ := raw.([]any)
		ids := webRPCList(row, 0)
		if webRPCString(ids, 0) != cid || webRPCString(ids, 1) != rid {
			continue
		}
		reply := webRPCList(row, 3)
		selected := webRPCString(reply, 3)
		for _, rawCandidate := range webRPCList(reply, 0) {
			candidate, _ := rawCandidate.([]any)
			id := webRPCString(candidate, 0)
			if strings.HasPrefix(id, "rc_") && (selected == "" || selected == id) {
				return id
			}
		}
	}
	return ""
}

func webRPCPayload(body, rpc string) []any {
	for _, line := range strings.Split(body, "\n") {
		var rows [][]any
		if json.Unmarshal([]byte(line), &rows) != nil {
			continue
		}
		for _, row := range rows {
			if webRPCString(row, 0) != "wrb.fr" || webRPCString(row, 1) != rpc {
				continue
			}
			var payload []any
			if json.Unmarshal([]byte(webRPCString(row, 2)), &payload) == nil {
				return payload
			}
		}
	}
	return nil
}

func webRPCList(row []any, i int) []any {
	if len(row) <= i {
		return nil
	}
	list, _ := row[i].([]any)
	return list
}

func webRPCString(row []any, i int) string {
	if len(row) <= i {
		return ""
	}
	s, _ := row[i].(string)
	return s
}
