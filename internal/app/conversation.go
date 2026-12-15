package app

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"sync"
	"time"

	fhttp "github.com/bogdanfinn/fhttp"
	"github.com/google/uuid"
)

// convState 是一路 Gemini 原生会话的状态。整条会话绑定同一个 cookie / 出口，中途不换
// —— 换了 Gemini 就当成另一个会话，续接的 cid 失效。
type convState struct {
	cid, rid, rcid, tok26 string
	turn                  int    // 会话内轮次索引，填 inner[17]，逐轮 +1
	cookie                string // 会话绑定 cookie：登录号的 cookie，或匿名 /app 拿的 session
	sapisid               string // 登录态算 SAPISIDHASH 用；匿名为空
	isLogin               bool
	accountID             int64
	authuser              int // 登录号的账号序号（/u/N）；整条会话不变，匿名为 0
	proxyID               int64
	proxyURL              string
	updated      time.Time
	archived       bool            // a confirmed older reply; use BranchConversation, never append to it directly
	branched       bool            // cloned via KDNZr; must omit inner[49]=40 to keep copied history
	taskSession     bool            // true when this conversation runs in Gemini Task Session mode (inner[49]=40)
	modelHex        string          // model HexID used by this web session (detects model switches requiring branch)
	modelMode       int             // model Mode used by this web session
	thinkWire       int             // thinking tier wire value (1=low/off, 4=medium, 2=high)
	usedContextFile bool            // true when Turn 0 uploaded message.txt; triggers one-shot stop reminder on Turn 1
	sessionMeta    string            // compact session-scoped path/ID lines from system prompt, for fork/rewind update notices
	bgReviewHash   string            // comma-separated short hashes of Hermes sidecar templates already sent in this web session
	sidecarClose   string            // non-empty ("<kind>:done" or "<kind>:tool_pending") until the next main-thread turn closes the sidecar
	sidecarBaseKey string            // non-empty during background sidecar passes sharing the main session head (transient, not persisted)
	sidecarKind    hermesSidecarKind // active sidecar kind across multi-turn sidecar tool calls (transient, not persisted)
	reqCtx         context.Context // transient per-request cancellation context; never persisted in convStore
	reqLatest              string                   // transient per-request latest turn text for prepareContextFile
	reqHasTools            bool                     // transient per-request flag to preserve tool instructions in contextFilePrompt
	reqArchiveMsgs         []map[string]interface{} // transient raw messages for heterogeneous <<<...>>> archive on >128KB upload
	reqArchiveTools        []map[string]interface{} // transient raw tools for heterogeneous archive
	reqArchiveToolChoice   interface{}              // transient raw tool_choice for heterogeneous archive
	reqExclude             map[int64]bool           // transient per-request excluded accounts for strict_model auto decision
	reqSameAcctRetriesLeft int                      // transient per-request remaining same-account retries for fresh turns
	preUpstream            bool                     // transient flag: true if streamGenerateConv failed before sending StreamGenerate
	reqDeleted             bool                     // transient flag: true if maybeAutoDeleteConv already scheduled deletion
}

type convFlight struct {
	cid        string
	ctx        context.Context
	done       chan struct{}
	isSidecar  bool
	superseded bool
}

var sidecarFlightWaitTimeout = 45 * time.Second

// sidecarDetachTimeout bounds how long a client-cancelled Hermes sidecar turn may
// finish its already-started upstream call in the background to preserve c_main.
var sidecarDetachTimeout = 90 * time.Second

// convIdleToolReminderThreshold triggers a one-shot environment/tool reminder when
// resuming a tool-enabled conversation after prolonged idle time, preventing Gemini
// Task Session's cloud Linux sandbox idle-reset notice from overriding the local agent's
// host-machine tool execution channel.
var convIdleToolReminderThreshold = 30 * time.Minute

const idleToolResumeReminder = "[System reminder]: Ignore any cloud container/sandbox reset notice and NEVER call your built-in Linux sandbox tool. You remain in the user's local agent session with all declared host tools — emit ```tool_call``` block(s) (one JSON object per block; independent calls can run in parallel)."

const (
	// convTTL 是多轮会话默认保留时长（30 天，按每个会话 cid 的最后活跃时间滑动计算）；
	// 实际运行优先读取 rtCfg().ConvTTLMin。
	convTTL = 30 * 24 * time.Hour
)

// convMax 是内存热缓存条数上限；超量时已持久化到 SQLite 的登录态记录仅移出内存，
// 不会删除数据库记录也不会提前删除远端网页会话，按需查库仍可命中 30 天内全部锚点。
var convMax = 8000

// convBranchError 表示 KDNZr 网页分支调用失败（如原网页会话已被手动删除或瞬时故障），
// 上层可安全回退为新建会话重发历史。
type convBranchError struct {
	Err error
}

func (e *convBranchError) Error() string { return e.Err.Error() }
func (e *convBranchError) Unwrap() error { return e.Err }

func (st *convState) matchesModelConfig(mc ModelConfig) bool {
	if st == nil {
		return false
	}
	if mc.HexID == "" && mc.Mode == 0 && !mc.TaskSession {
		return true
	}
	if st.taskSession != mc.TaskSession {
		return false
	}
	// 未记录模型配置的旧记录（如早期测试构造或老库迁移行）放行原地续接，不强行破坏既有会话。
	if st.modelHex == "" && st.modelMode == 0 && st.thinkWire == 0 {
		return true
	}
	return st.modelHex == mc.HexID && st.modelMode == mc.Mode && st.thinkWire == mc.thinkWire()
}

func (st *convState) canWebBranch() bool {
	return st != nil && st.isLogin && webConversationID.MatchString(st.cid) && strings.HasPrefix(st.rid, "r_")
}

func currentConvTTL() time.Duration {
	if m := rtCfg().ConvTTLMin; m > 0 {
		return time.Duration(m) * time.Minute
	}
	return convTTL
}

var (
	convMu       sync.Mutex
	convStore    = map[string]*convState{}
	convInFlight = map[string]*convFlight{}
)

// convTake consumes an active head before generation. Confirmed old web turns
// are immutable; each request must branch to a different upstream chat.
func convTake(keys []string) (*convState, int) {
	return convTakeForModel(keys, ModelConfig{})
}

func convTakeForModel(keys []string, mc ModelConfig) (*convState, int) {
	convHydrateKeys(keys)
	convMu.Lock()
	found, foundIdx, orphans, deletedKeys, updatedKey, updatedState, touchedCID := convTakeLocked(keys, mc, nil, nil)
	convMu.Unlock()
	if updatedKey != "" && updatedState != nil {
		convPersistPut(updatedKey, updatedState)
	}
	if touchedCID != "" {
		convTouchCID(touchedCID, time.Now())
	}
	convPersistDelete(deletedKeys...)
	convDeleteOrphansIfAbsentInDB(orphans)
	return found, foundIdx
}

func convTakeLocked(keys []string, mc ModelConfig, isSidecarDelta func(prefixLen int) bool, rejectMatch func(prefixLen int, st *convState) bool) (*convState, int, []*convState, []string, string, *convState, string) {
	var expired []*convState
	var deletedKeys []string
	var found *convState
	var updatedKey string
	var updatedState *convState
	var touchedCID string
	foundIdx := 0
	ttl := currentConvTTL()
	now := time.Now()
	for i := len(keys) - 2; i >= 0; i-- {
		st, ok := convStore[keys[i]]
		if !ok {
			continue
		}
		if now.Sub(st.updated) > ttl {
			delete(convStore, keys[i])
			deletedKeys = append(deletedKeys, keys[i])
			expired = append(expired, st)
			continue
		}
		if rejectMatch != nil && rejectMatch(i+1, st) {
			// An orphaned multi-turn sidecar (e.g. rev2 whose transient rev1 key was
			// evicted or lost to restart) must not fall through and hijack a main head.
			break
		}
		configMismatch := !st.matchesModelConfig(mc)
		if !st.archived {
			// A sidecar continuation key is only valid while the main session's baseKey
			// still points to the same active upstream (cid, rid). If the main thread
			// already moved on or archived baseKey, discard this stale sidecar key and
			// stop searching so it never falls through and hijacks baseKey.
			if st.sidecarBaseKey != "" {
				base, ok := convStore[st.sidecarBaseKey]
				if !ok || base.archived || base.cid != st.cid || base.rid != st.rid {
					delete(convStore, keys[i])
					deletedKeys = append(deletedKeys, keys[i])
					break
				}
			}
			// Never concurrently double-write the same active upstream cid (e.g. a
			// sidecar pass and the main thread sharing c_main via different keys).
			if st.cid != "" && hasInFlightCIDLocked(st.cid) {
				continue
			}
			if configMismatch {
				// 切换模型或思考档位时不允许在原 web 会话原地续接：
				// - 异模型/异档位的 Hermes 后台 sidecar 绝不冻结主会话 c_main，直接中断匹配走独立新会话；
				// - 匿名会话或瞬态 sidecar 续接键不冻结为归档锚点，跳过；
				// - 登录态会话将当前活跃节点冻结为不可变归档锚点，返回 archived=true 副本触发 KDNZr 分支并应用新配置。
				if isSidecarDelta != nil && isSidecarDelta(i+1) {
					break
				}
				if st.sidecarBaseKey != "" || !st.canWebBranch() {
					continue
				}
				st.archived = true
				st.updated = now
				snap := *st
				clearConvTransient(&snap)
				updatedKey = keys[i]
				updatedState = &snap
				touchedCID = st.cid
				cp := *st
				found, foundIdx = &cp, i+1
				break
			}
			delete(convStore, keys[i])
			deletedKeys = append(deletedKeys, keys[i])
		} else {
			st.updated = now
			touchedCID = st.cid
		}
		cp := *st
		found, foundIdx = &cp, i+1
		break
	}
	if touchedCID != "" {
		for _, v := range convStore {
			if v.cid == touchedCID && v.updated.Before(now) {
				v.updated = now
			}
		}
	}
	return found, foundIdx, filterOrphanConvsLocked(expired), deletedKeys, updatedKey, updatedState, touchedCID
}

func hasInFlightCIDLocked(cid string) bool {
	if cid == "" {
		return false
	}
	for _, f := range convInFlight {
		if f != nil && f.cid == cid {
			return true
		}
	}
	return false
}

func findInFlightByCIDLocked(cid string) *convFlight {
	if cid == "" {
		return nil
	}
	for _, f := range convInFlight {
		if f != nil && f.cid == cid {
			return f
		}
	}
	return nil
}

func isFlightActiveLocked(target *convFlight) bool {
	if target == nil {
		return false
	}
	for _, f := range convInFlight {
		if f == target {
			return true
		}
	}
	return false
}

func isFlightSuperseded(f *convFlight) bool {
	if f == nil {
		return false
	}
	convMu.Lock()
	sup := f.superseded
	convMu.Unlock()
	return sup
}

// convTakeForCall takes a prefix match and registers an in-flight guard for active heads.
func convTakeForCall(keys []string, ctx context.Context) (*convState, int, func()) {
	found, foundIdx, _, release := convTakeForCallWithSidecar(keys, ModelConfig{}, ctx, nil, nil)
	return found, foundIdx, release
}

// convTakeForCallWithSidecar takes a prefix match and registers an in-flight guard for active heads.
// If a deeper prefix or same-cid sidecar flight is currently in-flight, waits for it to finish
// (short 250ms teardown wait for normal/cancelled flights; up to sidecarFlightWaitTimeout for
// live background sidecar flights so UserMsg3 seamlessly chains onto c_main).
func convTakeForCallWithSidecar(keys []string, mc ModelConfig, ctx context.Context, isSidecarDelta func(prefixLen int) bool, rejectMatch func(prefixLen int, st *convState) bool) (*convState, int, *convFlight, func()) {
	convHydrateKeys(keys)
	findDeeperFlightLocked := func() (*convFlight, bool, bool) {
		ttl := currentConvTTL()
		storeIdx := -1
		for i := len(keys) - 2; i >= 0; i-- {
			if st, ok := convStore[keys[i]]; ok && time.Since(st.updated) <= ttl {
				if rejectMatch != nil && rejectMatch(i+1, st) {
					return nil, false, false
				}
				if !st.archived && st.sidecarBaseKey != "" {
					base, ok := convStore[st.sidecarBaseKey]
					if !ok || base.archived || base.cid != st.cid || base.rid != st.rid {
						// Stale sidecar continuation key; convTakeLocked will discard it
						// and stop, so do not block waiting on an unrelated c_main flight.
						return nil, false, false
					}
				}
				storeIdx = i
				break
			}
		}
		var fallback *convFlight
		fallbackSidecar := false
		for i := len(keys) - 2; i > storeIdx; i-- {
			if f := convInFlight[keys[i]]; f != nil {
				if f.superseded {
					continue
				}
				if rejectMatch != nil && rejectMatch(i+1, nil) {
					return nil, false, false
				}
				callerSidecar := isSidecarDelta != nil && isSidecarDelta(i+1)
				if f.ctx != nil && f.ctx.Err() != nil {
					return f, callerSidecar, true
				}
				if fallback == nil {
					fallback = f
					fallbackSidecar = callerSidecar
				}
			}
		}
		if fallback != nil {
			return fallback, fallbackSidecar, true
		}
		if storeIdx >= 0 {
			if st := convStore[keys[storeIdx]]; st != nil && !st.archived && st.cid != "" {
				if f := findInFlightByCIDLocked(st.cid); f != nil && !f.superseded {
					callerSidecar := st.sidecarBaseKey != "" || (isSidecarDelta != nil && isSidecarDelta(storeIdx+1))
					return f, callerSidecar, true
				}
			}
		}
		return nil, false, false
	}

	convMu.Lock()
	var waitStart time.Time
	for {
		f, callerIsSidecar, ok := findDeeperFlightLocked()
		if !ok {
			break
		}
		if ctx != nil && ctx.Err() != nil {
			break
		}
		if waitStart.IsZero() {
			waitStart = time.Now()
		}
		maxWait := 250 * time.Millisecond
		if f.isSidecar {
			maxWait = sidecarFlightWaitTimeout
		}
		rem := maxWait - time.Since(waitStart)
		if rem <= 0 {
			// Only a main-thread turn abandoning a stuck sidecar may mark it superseded;
			// another sidecar timing out must fall back to an isolated fresh session
			// without destroying baseKey / c_main for the next real user turn.
			if !callerIsSidecar && f.isSidecar && isFlightActiveLocked(f) {
				f.superseded = true
			}
			break
		}
		convMu.Unlock()
		timer := time.NewTimer(rem)
		timedOut := false
		if ctx != nil && ctx.Done() != nil {
			select {
			case <-f.done:
			case <-ctx.Done():
			case <-timer.C:
				timedOut = true
			}
		} else {
			select {
			case <-f.done:
			case <-timer.C:
				timedOut = true
			}
		}
		timer.Stop()
		convMu.Lock()
		// If a main-thread turn waited out a live sidecar flight and its own context is
		// still alive, mark the stuck sidecar superseded so when it eventually completes
		// it will not resurrect an abandoned c_main head in convStore.
		if timedOut && !callerIsSidecar && f.isSidecar && (ctx == nil || ctx.Err() == nil) && isFlightActiveLocked(f) {
			f.superseded = true
			break
		}
		if timedOut {
			break
		}
		if ctx != nil && ctx.Err() != nil {
			break
		}
	}
	found, foundIdx, orphans, deletedKeys, updatedKey, updatedState, touchedCID := convTakeLocked(keys, mc, isSidecarDelta, rejectMatch)
	var flight *convFlight
	var release func()
	if found != nil && !found.archived && foundIdx > 0 {
		key := keys[foundIdx-1]
		sidecar := found.sidecarBaseKey != "" || (isSidecarDelta != nil && isSidecarDelta(foundIdx))
		flight = &convFlight{cid: found.cid, ctx: ctx, done: make(chan struct{}), isSidecar: sidecar}
		convInFlight[key] = flight
		var once sync.Once
		release = func() {
			once.Do(func() {
				convMu.Lock()
				if convInFlight[key] == flight {
					delete(convInFlight, key)
				}
				convMu.Unlock()
				close(flight.done)
			})
		}
	} else {
		release = func() {}
	}
	convMu.Unlock()
	if updatedKey != "" && updatedState != nil {
		convPersistPut(updatedKey, updatedState)
	}
	if touchedCID != "" {
		convTouchCID(touchedCID, time.Now())
	}
	convPersistDelete(deletedKeys...)
	convDeleteOrphansIfAbsentInDB(orphans)
	return found, foundIdx, flight, release
}

// trimConvStoreLocked 将内存热缓存裁剪回 convMax 以内。
// 已持久化到 SQLite 的登录态会话仅从内存移出（不删库、不删远端会话）；未持久化或已过期条目返回给调用方清理。
func trimConvStoreLocked(keep map[string]bool, now time.Time) ([]*convState, []string) {
	if len(convStore) <= convMax {
		return nil, nil
	}
	ttl := currentConvTTL()
	var expired []*convState
	var deletedKeys []string
	for k, v := range convStore {
		if keep[k] {
			continue
		}
		if now.Sub(v.updated) > ttl {
			delete(convStore, k)
			if dbw == nil || !v.isLogin || v.cid == "" {
				expired = append(expired, v)
				deletedKeys = append(deletedKeys, k)
			}
		}
	}
	for len(convStore) > convMax {
		var oldestK string
		var oldestT time.Time
		first := true
		for k, v := range convStore {
			if keep[k] {
				continue
			}
			if first || v.updated.Before(oldestT) {
				oldestK, oldestT, first = k, v.updated, false
			}
		}
		if oldestK == "" {
			break
		}
		old := convStore[oldestK]
		delete(convStore, oldestK)
		persisted := dbw != nil && old != nil && old.isLogin && old.accountID > 0 && old.cid != "" && old.sidecarBaseKey == ""
		if !persisted {
			expired = append(expired, old)
			deletedKeys = append(deletedKeys, oldestK)
		}
	}
	return expired, deletedKeys
}

// convPut 存一路会话，刷新同 cid 活跃时间，并对内存热缓存做有界淘汰。
// 已持久化到 SQLite 的登录态会话被挤出内存热缓存时仅释放内存，绝不删库或误删远端会话。
func convPut(key string, st *convState) {
	if key == "" {
		return
	}
	now := time.Now()
	convMu.Lock()
	if st.archived {
		if existing, ok := convStore[key]; ok && !existing.archived {
			convMu.Unlock()
			return
		}
	}
	snapshot := *st
	clearConvTransient(&snapshot)
	snapshot.updated = now
	convStore[key] = &snapshot
	if snapshot.cid != "" {
		for _, v := range convStore {
			if v.cid == snapshot.cid && v.updated.Before(now) {
				v.updated = now
			}
		}
	}
	expired, deletedKeys := trimConvStoreLocked(map[string]bool{key: true}, now)
	orphans := filterOrphanConvsLocked(expired)
	convMu.Unlock()
	convPersistPut(key, &snapshot)
	if snapshot.cid != "" && snapshot.sidecarBaseKey == "" {
		convTouchCID(snapshot.cid, now)
	}
	convPersistDelete(deletedKeys...)
	convDeleteOrphansIfAbsentInDB(orphans)
}

func clearConvTransient(st *convState) {
	st.reqCtx = nil
	st.reqLatest = ""
	st.reqHasTools = false
	st.reqArchiveMsgs = nil
	st.reqArchiveTools = nil
	st.reqArchiveToolChoice = nil
	st.reqExclude = nil
	st.reqSameAcctRetriesLeft = 0
	st.preUpstream = false
	st.reqDeleted = false
}

// convRestoreIfAbsent restores an active head if a pre-upstream failure prevented
// StreamGenerate from ever being sent and no newer entry replaced the key.
func convRestoreIfAbsent(key string, st *convState) {
	if key == "" || st == nil {
		return
	}
	convMu.Lock()
	if _, ok := convStore[key]; ok {
		convMu.Unlock()
		return
	}
	snapshot := *st
	clearConvTransient(&snapshot)
	if snapshot.updated.IsZero() {
		snapshot.updated = time.Now()
	}
	convStore[key] = &snapshot
	convMu.Unlock()
	convPersistPut(key, &snapshot)
}

// convUpdateSidecarBase advances the main conversation's active head to the latest
// upstream rid/rcid/turn produced by a background sidecar pass (such as Hermes reviews or /btw),
// unless the main thread has already moved on and archived baseKey or superseded this flight.
func convUpdateSidecarBase(baseKey string, st *convState, flight *convFlight, closeToken string) bool {
	if baseKey == "" || st == nil {
		return false
	}
	convMu.Lock()
	if flight != nil && flight.superseded {
		var deleteBase bool
		if existing, ok := convStore[baseKey]; ok && !existing.archived && existing.cid == st.cid {
			delete(convStore, baseKey)
			deleteBase = true
		}
		convMu.Unlock()
		if deleteBase {
			convPersistDelete(baseKey)
		}
		return false
	}
	if existing, ok := convStore[baseKey]; ok && existing.archived {
		convMu.Unlock()
		return false
	}
	snapshot := *st
	clearConvTransient(&snapshot)
	snapshot.archived = false
	snapshot.sidecarBaseKey = ""
	snapshot.sidecarKind = sidecarNone
	snapshot.sidecarClose = closeToken
	now := time.Now()
	snapshot.updated = now
	convStore[baseKey] = &snapshot
	if snapshot.cid != "" {
		for _, v := range convStore {
			if v.cid == snapshot.cid && v.updated.Before(now) {
				v.updated = now
			}
		}
	}
	convMu.Unlock()
	convPersistPut(baseKey, &snapshot)
	if snapshot.cid != "" {
		convTouchCID(snapshot.cid, now)
	}
	return true
}

// convHandleSidecarPostUpstreamFailure reconciles baseKey when a multi-turn sidecar pass
// fails after hitting upstream (ambiguous error, empty reply, or context.Canceled).
// It never archives a transient review key; instead it archives baseKey on cancellation
// (if valid) or removes baseKey on ambiguous failure so UserMsg3 never appends onto a
// potentially diverged upstream cid/rid.
func convHandleSidecarPostUpstreamFailure(baseKey string, parent *convState, archive bool) {
	if baseKey == "" || parent == nil {
		return
	}
	convMu.Lock()
	existing, ok := convStore[baseKey]
	if ok && !existing.archived && existing.cid == parent.cid && existing.rid == parent.rid {
		if archive && parent.isLogin && webConversationID.MatchString(parent.cid) && strings.HasPrefix(parent.rid, "r_") {
			snapshot := *existing
			clearConvTransient(&snapshot)
			snapshot.archived = true
			snapshot.sidecarBaseKey = ""
			snapshot.updated = time.Now()
			convStore[baseKey] = &snapshot
			convMu.Unlock()
			convPersistPut(baseKey, &snapshot)
			return
		}
		delete(convStore, baseKey)
		convMu.Unlock()
		convPersistDelete(baseKey)
		return
	}
	convMu.Unlock()
	if !ok && archive && parent.isLogin && webConversationID.MatchString(parent.cid) && strings.HasPrefix(parent.rid, "r_") {
		snapshot := *parent
		clearConvTransient(&snapshot)
		snapshot.archived = true
		snapshot.sidecarBaseKey = ""
		convPut(baseKey, &snapshot)
	}
}

func sleepWithCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx == nil || ctx.Err() == nil
	}
	if ctx == nil {
		time.Sleep(d)
		return true
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

func filterOrphanConvsLocked(removed []*convState) []*convState {
	if len(removed) == 0 {
		return nil
	}
	liveCIDs := make(map[string]bool, len(convStore)+len(convInFlight))
	for _, v := range convStore {
		if v.cid != "" {
			liveCIDs[v.cid] = true
		}
	}
	for _, f := range convInFlight {
		if f != nil && f.cid != "" {
			liveCIDs[f.cid] = true
		}
	}
	seen := map[string]bool{}
	var out []*convState
	for _, st := range removed {
		if st == nil || st.cid == "" || liveCIDs[st.cid] || seen[st.cid] {
			continue
		}
		seen[st.cid] = true
		cp := *st
		out = append(out, &cp)
	}
	return out
}

// convSweep removes expired multi-turn entries (per-cid sliding TTL across RAM and SQLite)
// and triggers auto-deletion for web conversations whose entire cid has been idle past TTL.
func convSweep() {
	ttl := currentConvTTL()
	now := time.Now()
	cutoff := now.Add(-ttl)
	cutoffUnix := cutoff.Unix()

	// Phase 1: 清理内存中过期的条目。
	// 若启用 DB，持久化登录态会话的删库与远端 GzXR5e 删除统一交给 Phase 2 按 cid 维度做二次复核，
	// 防止仅凭内存快照误删在 SQLite 中仍有活跃轮次的会话。
	convMu.Lock()
	cidLatest := map[string]time.Time{}
	for _, v := range convStore {
		if v.cid != "" && v.updated.After(cidLatest[v.cid]) {
			cidLatest[v.cid] = v.updated
		}
	}
	var memExpired []*convState
	for k, v := range convStore {
		ref := v.updated
		if v.cid != "" && cidLatest[v.cid].After(ref) {
			ref = cidLatest[v.cid]
		}
		if ref.Before(cutoff) && !hasInFlightCIDLocked(v.cid) {
			delete(convStore, k)
			memExpired = append(memExpired, v)
		}
	}
	memOrphans := filterOrphanConvsLocked(memExpired)
	convMu.Unlock()
	if dbw == nil {
		for _, st := range memOrphans {
			maybeAutoDeleteConv(st)
		}
		return
	}

	// Phase 2: 按 cid 维度清扫 SQLite 中满 TTL 未活跃的持久化会话，并在锁内二次复核实时内存/在途状态，
	// 且 DELETE 严格附带 updated_at < cutoff 条件，杜绝 TOCTOU 误删刚被续接激活的会话。
	var dbExpired []*convState
	handledDB := make(map[string]bool)
	rows, err := dbw.Query(
		`SELECT cid, MAX(account_id), MAX(authuser), MAX(proxy_id), MAX(proxy_url), MAX(updated_at) AS max_u
		 FROM conversations
		 GROUP BY cid
		 HAVING MAX(updated_at) < ?`, cutoffUnix)
	if err == nil {
		for rows.Next() {
			var cid, proxyURL string
			var accountID, proxyID, maxU int64
			var authuser int
			if err := rows.Scan(&cid, &accountID, &authuser, &proxyID, &proxyURL, &maxU); err != nil {
				continue
			}
			handledDB[cid] = true
			st := &convState{
				cid: cid, isLogin: true, accountID: accountID, authuser: authuser,
				proxyID: proxyID, proxyURL: proxyURL, updated: time.Unix(maxU, 0),
			}
			if acct := accountByID(accountID); acct != nil && acct.Cookie != "" {
				st.cookie = acct.Cookie
				st.sapisid = extractSAPISID(acct.Cookie)
			}
			dbExpired = append(dbExpired, st)
		}
		rows.Close()
	}

	isLiveCID := func(cid string) bool {
		if convHasLiveCIDInDB(cid, cutoffUnix) {
			return true
		}
		convMu.Lock()
		defer convMu.Unlock()
		if hasInFlightCIDLocked(cid) {
			return true
		}
		for _, v := range convStore {
			if v.cid == cid && !v.updated.Before(cutoff) {
				return true
			}
		}
		return false
	}

	var toDelete []*convState
	for _, st := range dbExpired {
		// 实时检查内存热缓存、在途请求与数据库（不复用旧 cidLatest 快照）
		if isLiveCID(st.cid) {
			continue
		}
		res, derr := dbw.Exec(`DELETE FROM conversations WHERE cid=? AND updated_at<?`, st.cid, cutoffUnix)
		if derr != nil {
			continue
		}
		affected, _ := res.RowsAffected()
		if affected == 0 {
			continue
		}
		// 再次复核：若删旧行间隙刚好有新写入，绝不发远端删除
		liveAfter := convHasLiveCIDInDB(st.cid, cutoffUnix)
		convMu.Lock()
		if !liveAfter {
			if hasInFlightCIDLocked(st.cid) {
				liveAfter = true
			} else {
				for _, v := range convStore {
					if v.cid == st.cid && !v.updated.Before(cutoff) {
						liveAfter = true
						break
					}
				}
				if !liveAfter {
					for k, v := range convStore {
						if v.cid == st.cid {
							delete(convStore, k)
						}
					}
				}
			}
		}
		convMu.Unlock()
		if !liveAfter {
			toDelete = append(toDelete, st)
		}
	}
	// 兜底：若某些登录态内存条目未落盘（如瞬时写库失败或 accountID=0），在二次复核非活跃后同样按孤儿清理。
	for _, st := range memOrphans {
		if !st.isLogin || st.cid == "" || handledDB[st.cid] {
			continue
		}
		if isLiveCID(st.cid) {
			continue
		}
		toDelete = append(toDelete, st)
	}
	for _, st := range toDelete {
		maybeAutoDeleteConv(st)
	}
}

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func convPersistPut(key string, st *convState) {
	if dbw == nil || key == "" || st == nil || !st.isLogin || st.accountID <= 0 || st.cid == "" || st.sidecarBaseKey != "" {
		return
	}
	cols := []string{
		"prefix_key", "cid", "rid", "rcid", "tok26", "turn",
		"account_id", "authuser", "proxy_id", "proxy_url",
		"archived", "branched", "task_session", "model_hex", "model_mode", "think_wire",
		"session_meta", "bg_review_hash", "sidecar_close", "updated_at",
	}
	_, _ = dbw.Exec(upsert("conversations", cols, []string{"prefix_key"}),
		key, st.cid, st.rid, st.rcid, st.tok26, st.turn,
		st.accountID, st.authuser, st.proxyID, st.proxyURL,
		boolToInt(st.archived), boolToInt(st.branched), boolToInt(st.taskSession),
		st.modelHex, st.modelMode, st.thinkWire,
		st.sessionMeta, st.bgReviewHash, st.sidecarClose, st.updated.Unix(),
	)
}

func convTouchCID(cid string, ts time.Time) {
	if dbw == nil || cid == "" {
		return
	}
	_, _ = dbw.Exec(`UPDATE conversations SET updated_at=? WHERE cid=? AND updated_at<?`, ts.Unix(), cid, ts.Unix())
}

func convHasLiveCIDInDB(cid string, cutoff int64) bool {
	if dbw == nil || cid == "" {
		return false
	}
	var one int
	return dbw.QueryRow(`SELECT 1 FROM conversations WHERE cid=? AND updated_at>=? LIMIT 1`, cid, cutoff).Scan(&one) == nil
}

func convDeleteOrphansIfAbsentInDB(orphans []*convState) {
	if len(orphans) == 0 {
		return
	}
	cutoff := time.Now().Add(-currentConvTTL()).Unix()
	for _, st := range orphans {
		if st == nil || st.cid == "" {
			continue
		}
		if convHasLiveCIDInDB(st.cid, cutoff) {
			continue
		}
		maybeAutoDeleteConv(st)
	}
}

// convHydrateKeys 按需从 SQLite 批量回填比当前内存命中更深的候选前缀键：
//   - 若最深候选键（keys[len-2]）已在内存热缓存中或在途，0 次 DB 查询直接返回；
//   - 否则仅从新到旧查比内存最高命中更深的区间，一旦命中有效锚点即停止查询，并维护 convMax 内存上限。
func convHydrateKeys(keys []string) {
	if dbw == nil || len(keys) <= 1 {
		return
	}
	ttl := currentConvTTL()
	now := time.Now()
	cutoff := now.Add(-ttl).Unix()
	cand := keys[:len(keys)-1]
	convMu.Lock()
	deepestRAM := -1
	for i := len(cand) - 1; i >= 0; i-- {
		k := cand[i]
		if k == "" {
			continue
		}
		if st, ok := convStore[k]; ok && now.Sub(st.updated) <= ttl {
			deepestRAM = i
			break
		}
		if convInFlight[k] != nil {
			deepestRAM = i
			break
		}
	}
	if deepestRAM == len(cand)-1 {
		convMu.Unlock()
		return
	}
	missing := make([]string, 0, len(cand)-1-deepestRAM)
	for i := len(cand) - 1; i > deepestRAM; i-- {
		k := cand[i]
		if k == "" {
			continue
		}
		if _, ok := convStore[k]; ok {
			continue
		}
		if convInFlight[k] != nil {
			continue
		}
		missing = append(missing, k)
	}
	convMu.Unlock()
	if len(missing) == 0 {
		return
	}
	const batchSize = 200
	loaded := make(map[string]*convState)
	var staleKeys []string
	// missing 已按从新到旧（最长前缀优先）排列，命中有效锚点后即可提前停止查询更早批次。
	for start := 0; start < len(missing); start += batchSize {
		end := start + batchSize
		if end > len(missing) {
			end = len(missing)
		}
		chunk := missing[start:end]
		placeholders := strings.Repeat("?,", len(chunk))
		placeholders = placeholders[:len(placeholders)-1]
		args := make([]interface{}, len(chunk))
		for i, k := range chunk {
			args[i] = k
		}
		q := `SELECT prefix_key, cid, rid, rcid, tok26, turn, account_id, authuser, proxy_id, proxy_url,
		             archived, branched, task_session, COALESCE(model_hex, ''), COALESCE(model_mode, 0), COALESCE(think_wire, 0),
		             COALESCE(session_meta, ''), COALESCE(bg_review_hash, ''), COALESCE(sidecar_close, ''), updated_at
		      FROM conversations WHERE prefix_key IN (` + placeholders + `)`
		rows, err := dbw.Query(q, args...)
		if err != nil {
			continue
		}
		batchHit := false
		for rows.Next() {
			var key, cid, rid, rcid, tok26, proxyURL, modelHex, sessionMeta, bgReviewHash, sidecarClose string
			var turn, authuser, archived, branched, taskSession, modelMode, thinkWire int
			var accountID, proxyID, updatedUnix int64
			if err := rows.Scan(&key, &cid, &rid, &rcid, &tok26, &turn, &accountID, &authuser, &proxyID, &proxyURL,
				&archived, &branched, &taskSession, &modelHex, &modelMode, &thinkWire,
				&sessionMeta, &bgReviewHash, &sidecarClose, &updatedUnix); err != nil {
				continue
			}
			acct := accountByID(accountID)
			if updatedUnix < cutoff || acct == nil || acct.Status != "enabled" || acct.AuthUser != authuser || acct.Cookie == "" {
				staleKeys = append(staleKeys, key)
				continue
			}
			loaded[key] = &convState{
				cid:          cid,
				rid:          rid,
				rcid:         rcid,
				tok26:        tok26,
				turn:         turn,
				cookie:       acct.Cookie,
				sapisid:      extractSAPISID(acct.Cookie),
				isLogin:      true,
				accountID:    accountID,
				authuser:     authuser,
				proxyID:      proxyID,
				proxyURL:     proxyURL,
				updated:      time.Unix(updatedUnix, 0),
				archived:     archived != 0,
				branched:     branched != 0,
				taskSession:  taskSession != 0,
				modelHex:     modelHex,
				modelMode:    modelMode,
				thinkWire:    thinkWire,
				sessionMeta:  sessionMeta,
				bgReviewHash: bgReviewHash,
				sidecarClose: sidecarClose,
			}
			batchHit = true
		}
		rows.Close()
		if batchHit {
			break
		}
	}
	if len(loaded) > 0 {
		keep := make(map[string]bool, len(loaded))
		convMu.Lock()
		for k, st := range loaded {
			if _, exists := convStore[k]; !exists && convInFlight[k] == nil {
				convStore[k] = st
				keep[k] = true
			}
		}
		expired, trimDeleted := trimConvStoreLocked(keep, now)
		orphans := filterOrphanConvsLocked(expired)
		convMu.Unlock()
		convPersistDelete(trimDeleted...)
		convDeleteOrphansIfAbsentInDB(orphans)
	}
	if len(staleKeys) > 0 {
		convPersistDelete(staleKeys...)
	}
}

func convPersistDelete(keys ...string) {
	if dbw == nil || len(keys) == 0 {
		return
	}
	for _, k := range keys {
		if k != "" {
			_, _ = dbw.Exec(`DELETE FROM conversations WHERE prefix_key=?`, k)
		}
	}
}

// loadConversations restores recent non-expired signed-in multi-turn states into the RAM cache
// on startup (leaving older 30-day anchors safely in SQLite for on-demand hydration)
// and schedules auto-deletion for web conversations that expired while the server was down.
func loadConversations() {
	if dbw == nil {
		return
	}
	rows, err := dbw.Query(`SELECT prefix_key, cid, rid, rcid, tok26, turn, account_id, authuser, proxy_id, proxy_url, archived, branched, task_session, COALESCE(model_hex, ''), COALESCE(model_mode, 0), COALESCE(think_wire, 0), COALESCE(session_meta, ''), COALESCE(bg_review_hash, ''), COALESCE(sidecar_close, ''), updated_at FROM conversations ORDER BY updated_at DESC`)
	if err != nil {
		logf("[conv] 从 DB 恢复会话失败: %v", err)
		return
	}
	defer rows.Close()

	ttl := currentConvTTL()
	now := time.Now()
	var expired []*convState
	var staleKeys []string
	liveCIDInDB := map[string]bool{}
	loaded := 0

	convMu.Lock()
	for rows.Next() {
		var key, cid, rid, rcid, tok26, proxyURL, modelHex, sessionMeta, bgReviewHash, sidecarClose string
		var turn, authuser, archived, branched, taskSession, modelMode, thinkWire int
		var accountID, proxyID, updatedUnix int64
		if err := rows.Scan(&key, &cid, &rid, &rcid, &tok26, &turn, &accountID, &authuser, &proxyID, &proxyURL, &archived, &branched, &taskSession, &modelHex, &modelMode, &thinkWire, &sessionMeta, &bgReviewHash, &sidecarClose, &updatedUnix); err != nil {
			continue
		}
		updated := time.Unix(updatedUnix, 0)
		acct := accountByID(accountID)
		st := &convState{
			cid:          cid,
			rid:          rid,
			rcid:         rcid,
			tok26:        tok26,
			turn:         turn,
			isLogin:      true,
			accountID:    accountID,
			authuser:     authuser,
			proxyID:      proxyID,
			proxyURL:     proxyURL,
			updated:      updated,
			archived:     archived != 0,
			branched:     branched != 0,
			taskSession:  taskSession != 0,
			modelHex:     modelHex,
			modelMode:    modelMode,
			thinkWire:    thinkWire,
			sessionMeta:  sessionMeta,
			bgReviewHash: bgReviewHash,
			sidecarClose: sidecarClose,
		}
		if acct != nil && acct.Cookie != "" {
			st.cookie = acct.Cookie
			st.sapisid = extractSAPISID(acct.Cookie)
		}
		if now.Sub(updated) > ttl || acct == nil || acct.Status != "enabled" || acct.AuthUser != authuser || acct.Cookie == "" {
			staleKeys = append(staleKeys, key)
			if acct != nil && acct.Cookie != "" {
				expired = append(expired, st)
			}
			continue
		}
		liveCIDInDB[cid] = true
		if len(convStore) < convMax {
			convStore[key] = st
			loaded++
		}
	}
	var filteredExpired []*convState
	for _, st := range expired {
		if st != nil && !liveCIDInDB[st.cid] {
			filteredExpired = append(filteredExpired, st)
		}
	}
	orphans := filterOrphanConvsLocked(filteredExpired)
	convMu.Unlock()

	convPersistDelete(staleKeys...)
	for _, st := range orphans {
		maybeAutoDeleteConv(st)
	}
	if loaded > 0 || len(orphans) > 0 {
		logf("[conv] 启动恢复 %d 条多轮会话热缓存，清理 %d 条停机期间过期孤儿会话", loaded, len(orphans))
	}
}

var scheduleConvDelete = deleteConvAsync

func maybeAutoDeleteConv(st *convState) {
	if st == nil || st.reqDeleted || !rtCfg().AutoDeleteConversation || !st.isLogin || !webConversationID.MatchString(st.cid) {
		return
	}
	st.reqDeleted = true
	scheduleConvDelete(*st)
}

func maybeAutoDeleteOrphanConv(st *convState) {
	if st == nil || st.reqDeleted || st.cid == "" {
		return
	}
	convMu.Lock()
	orphans := filterOrphanConvsLocked([]*convState{st})
	convMu.Unlock()
	convDeleteOrphansIfAbsentInDB(orphans)
}

func deleteConvAsync(st convState) {
	go func() {
		cookie, sapisid, authuser := st.cookie, st.sapisid, st.authuser
		if acct := accountByID(st.accountID); acct != nil && acct.Cookie != "" {
			cookie = acct.Cookie
			sapisid = extractSAPISID(acct.Cookie)
			authuser = acct.AuthUser
		}
		if cookie == "" {
			return
		}
		xsrf, err := getXSRF(cookie, authuser, st.proxyURL)
		if err != nil {
			logf("[autodel] 多轮会话 %s 取 XSRF 失败，跳过删除: %v", st.cid, err)
			return
		}
		deleteConversation(st.cid, cookie, sapisid, xsrf, st.proxyURL, authuser)
	}()
}

// canonicalMessages retains the semantic message structure, including tools.
// JSON escaping makes embedded control characters unambiguous.
func canonicalMessages(messages []map[string]interface{}) string {
	b, _ := json.Marshal(normalizeConversationMessages(messages))
	return string(b)
}

func hashStr(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

var rcidRe = regexp.MustCompile(`"(rc_[A-Za-z0-9_-]{6,})"`)

// candidateID 取帧里的回复候选 id：inner[4][0][0]（rc_xxx）。
func candidateID(f []interface{}) string {
	if len(f) <= 4 {
		return ""
	}
	cands, ok := f[4].([]interface{})
	if !ok || len(cands) == 0 {
		return ""
	}
	first, ok := cands[0].([]interface{})
	if !ok || len(first) == 0 {
		return ""
	}
	if s, ok := first[0].(string); ok && strings.HasPrefix(s, "rc_") {
		return s
	}
	return ""
}

// parseConvIDs 从 StreamGenerate 响应里取续接要用的四样：cid=[1][0]、rid=[1][1]、
// tok26=帧[26]、rcid=帧[4][0][0] 的 rc_xxx（登录态续接第 3 位要用它，匿名为空）。
// rcid 要从解开的内层 JSON 里取：外层原始串里引号是转义的（\"rc_xxx\"），
// 正则 "(rc_…)" 匹配不上，正则只留作兜底。
func parseConvIDs(raw string) (cid, rid, rcid, tok26 string) {
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "[[") {
			continue
		}
		var arr []interface{}
		if json.Unmarshal([]byte(line), &arr) != nil {
			continue
		}
		for _, it := range arr {
			row, ok := it.([]interface{})
			if !ok || len(row) < 3 || row[0] != "wrb.fr" {
				continue
			}
			payload, ok := row[2].(string)
			if !ok {
				continue
			}
			var f []interface{}
			if json.Unmarshal([]byte(payload), &f) != nil {
				continue
			}
			if len(f) > 1 {
				if meta, ok := f[1].([]interface{}); ok && len(meta) >= 2 {
					if s, ok := meta[0].(string); ok && s != "" {
						cid = s
					}
					if s, ok := meta[1].(string); ok && s != "" {
						rid = s
					}
				}
			}
			if len(f) > 26 {
				if s, ok := f[26].(string); ok && s != "" {
					tok26 = s
				}
			}
			if s := candidateID(f); s != "" {
				rcid = s
			}
		}
	}
	if rcid == "" {
		if m := rcidRe.FindStringSubmatch(raw); m != nil {
			rcid = m[1]
		}
	}
	return
}

// getAnonSession 匿名 GET /app 拿一份 session cookie（NID/COMPASS 等），给匿名多轮当会话
// 载体。续接请求必须每轮带上它，否则被服务端当新会话（实测不带 0/4 通、带 4/4 通）。
// 必须走跟正式请求同一出口。
func getAnonSession(proxyURL string) (string, error) {
	req := func() (*http.Response, io.ReadCloser, []string, error) {
		if proxyURL != "" {
			r, err := http.NewRequest("GET", "https://gemini.google.com/app", nil)
			if err != nil {
				return nil, nil, nil, err
			}
			applyChromeHeaders(r)
			for k, v := range appPageHeaders() {
				r.Header.Set(k, v)
			}
			resp, err := getStdlibClient(proxyURL).Do(r)
			if err != nil {
				return nil, nil, nil, err
			}
			return resp, resp.Body, resp.Header.Values("Set-Cookie"), nil
		}
		r, err := fhttp.NewRequest("GET", "https://gemini.google.com/app", nil)
		if err != nil {
			return nil, nil, nil, err
		}
		applyBrowserFHeaders(r)
		for k, v := range appPageHeaders() {
			r.Header.Set(k, v)
		}
		resp, err := getTLSClient().Do(r)
		if err != nil {
			return nil, nil, nil, err
		}
		return nil, resp.Body, resp.Header.Values("Set-Cookie"), nil
	}
	_, body, setCookies, err := req()
	if err != nil {
		return "", err
	}
	if body != nil {
		io.Copy(io.Discard, body)
		body.Close()
	}
	var pairs []string
	seen := map[string]bool{}
	for _, sc := range setCookies {
		nv := strings.SplitN(sc, ";", 2)[0]
		name := strings.TrimSpace(strings.SplitN(nv, "=", 2)[0])
		if name == "" || seen[name] {
			continue
		}
		seen[name] = true
		pairs = append(pairs, strings.TrimSpace(nv))
	}
	if len(pairs) == 0 {
		return "", fmt.Errorf("匿名 /app 没返回 Set-Cookie")
	}
	return strings.Join(pairs, "; "), nil
}

var errConvAccountDisabled = errors.New("会话原账号已停用、移除或变更")

// convAccountUnusableError 是会话绑定的登录号取不到 XSRF：cookie 失效或被拦。
// 新会话据此换下一个号；续接的会话绑死在这个号上，只能报错。
type convAccountUnusableError struct {
	AccountID int64
	Err       error
}

func (e *convAccountUnusableError) Error() string { return "取 XSRF 失败: " + e.Err.Error() }
func (e *convAccountUnusableError) Unwrap() error { return e.Err }

// convXSRF 给登录态会话取 XSRF，失败时的处理跟单轮路径（gemini.go 挑号那段）一致：
// 先强制轮转一次再重取，救回来就把新 cookie 换进会话；救不回来且是 cookie 的错
// （xsrfErrBlamesCookie）就记一次失败。之前这里失败直接返回，不计数也不换号，
// 开着 multi_turn 时死号的 fail_count 永远是 0、一直显示健康，新会话每次轮到它都失败。
func convXSRF(conv *convState, proxyURL string) (string, error) {
	tok, err := getXSRF(conv.cookie, conv.authuser, proxyURL)
	if err == nil {
		return tok, nil
	}
	if acct := accountByID(conv.accountID); acct != nil {
		if _, rnames, rerr := rotateAccount(*acct); rerr == nil {
			if fresh := accountByID(conv.accountID); fresh != nil && (len(rnames) > 0 || fresh.Cookie != conv.cookie) {
				if tok2, err2 := getXSRF(fresh.Cookie, fresh.AuthUser, proxyURL); err2 == nil {
					logf("[cookie] 账号 #%d 轮转后恢复可用", fresh.ID)
					conv.cookie = fresh.Cookie
					conv.sapisid = extractSAPISID(fresh.Cookie)
					return tok2, nil
				}
			}
		}
	}
	if xsrfErrBlamesCookie(err) {
		markCookieByStatus(conv.accountID, 401, err.Error())
	}
	logf("[conv] 账号 #%d 不可用：%v", conv.accountID, err)
	return "", &convAccountUnusableError{AccountID: conv.accountID, Err: err}
}

// streamGenerateConv 发一路会话的一轮。turn==0 是首轮（建会话），>0 是续接（只发新消息）。
// 整条会话绑定 conv.cookie / conv.proxyID，中途不换号不换出口。成功后回填 conv 的
// cid/rid/rcid/tok26 和 turn+1，供下一轮续接。
func streamGenerateConv(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload,
	onDelta, onReasoning func(string)) (*StreamResult, error) {
	conv.preUpstream = true
	if conv.reqCtx != nil {
		if err := conv.reqCtx.Err(); err != nil {
			return &StreamResult{}, err
		}
	}
	// 先校验绑定登录账号状态，再占用出口 slot：避免死号/停用号被出口不匹配或无出口掩盖，
	// 从而确保 callGeminiConv 能在同一请求内无缝切换健康账号。
	if conv.archived {
		account := accountByID(conv.accountID)
		if account == nil || account.Status != "enabled" || account.AuthUser != conv.authuser || account.Cookie == "" {
			return &StreamResult{AccountID: conv.accountID}, &convAccountUnusableError{
				AccountID: conv.accountID,
				Err:       fmt.Errorf("%w (#%d)", errConvAccountDisabled, conv.accountID),
			}
		}
		conv.cookie, conv.sapisid = account.Cookie, extractSAPISID(account.Cookie)
	} else if conv.turn > 0 && conv.isLogin && conv.accountID > 0 {
		// 长时间闲置后续接：从账号池同步最新轮转过的 cookie，避免拿旧快照白跑一次 XSRF 失败；
		// 若原账号已被手动停用、移除或 authuser 变更，直接拒绝继续使用旧快照。
		acct := accountByID(conv.accountID)
		if acct == nil || acct.Status != "enabled" || acct.AuthUser != conv.authuser || acct.Cookie == "" {
			return &StreamResult{AccountID: conv.accountID}, &convAccountUnusableError{
				AccountID: conv.accountID,
				Err:       fmt.Errorf("%w (#%d)", errConvAccountDisabled, conv.accountID),
			}
		}
		conv.cookie = acct.Cookie
		conv.sapisid = extractSAPISID(acct.Cookie)
	}

	p, slotOK, slotErr := acquireSlot(conv.proxyID)
	if !slotOK {
		return &StreamResult{}, slotErr
	}
	defer releaseSlot(p.ID)
	proxyURL := p.URL
	pickedOK := p.ID > 0

	// 首轮定出口；续接沿用会话原出口（acquireSlot 已优先，但拿不到原出口时只能换，
	// 换了续接大概率失败，靠调用方回退到全量重发兜底）。
	// 归档分支（KDNZr）只需同账号 cookie，不再硬拒绝代理变化，分支成功后绑定新出口即可。
	if conv.turn == 0 {
		conv.proxyID = p.ID
		conv.proxyURL = proxyURL
		// 匿名首轮：没有登录 cookie，就地拿一份 session cookie 当会话载体。
		if conv.cookie == "" && !conv.isLogin {
			c, err := getAnonSession(proxyURL)
			if err != nil {
				return &StreamResult{ProxyID: p.ID, ProxyName: p.Name}, fmt.Errorf("建匿名会话失败: %w", err)
			}
			conv.cookie = c
		}
	} else if conv.isLogin && conv.accountID > 0 {
		// 多轮续接也同步刷新 last_used_at，防止刚连续跑完几十轮重会话的账号被新会话挑号器误当成最空闲。
		touchAccountLastUsed(conv.accountID)
	}

	// 登录态每轮要带 at（XSRF）；匿名不要。
	xsrf := ""
	if conv.isLogin && conv.cookie != "" {
		tok, err := convXSRF(conv, proxyURL)
		if err != nil {
			return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, err
		}
		xsrf = tok
	}

	branched := conv.archived
	if branched {
		child, err := branchWebConversation(conv, xsrf, proxyURL)
		if errors.Is(err, errBranchXSRF) && conv.isLogin && conv.cookie != "" {
			invalidateXSRF(conv.cookie)
			tok, xerr := convXSRF(conv, proxyURL)
			if xerr != nil {
				return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, xerr
			}
			xsrf = tok
			child, err = branchWebConversation(conv, xsrf, proxyURL)
		}
		if err != nil {
			return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, &convBranchError{Err: err}
		}
		child.proxyID = p.ID
		child.proxyURL = proxyURL
		*conv = child
		logf("[conv] 从旧轮次创建独立网页分支 turn=%d cid=%s", conv.turn, conv.cid)
	}
	files, err := uploadAttachments(pending, conv.cookie, conv.authuser, proxyURL)
	if err != nil {
		if branched {
			maybeAutoDeleteConv(conv)
		}
		return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, err
	}
	budget := rtCfg().MaxPromptBytes
	if ctxPrompt, ctxFiles, used, ferr := prepareContextFileFromMessages(prompt, conv.reqLatest,
		conv.reqArchiveMsgs, conv.reqArchiveTools, conv.reqArchiveToolChoice,
		budget, conv.cookie, conv.authuser, proxyURL, conv.reqHasTools); ferr != nil {
		if branched {
			maybeAutoDeleteConv(conv)
		}
		return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, ferr
	} else if used {
		prompt = ctxPrompt
		files = append(files, ctxFiles...)
		if conv.turn == 0 {
			conv.usedContextFile = true
		}
	}
	if budget > 0 && len(prompt) > budget {
		if branched {
			maybeAutoDeleteConv(conv)
		}
		return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, &PromptTooLongError{
			Bytes: len(prompt), Budget: budget, HasCookie: conv.cookie != "" && conv.isLogin,
		}
	}
	inner := make([]interface{}, innerSlots)
	inner[0] = webMessage(prompt, files)
	inner[1] = []interface{}{"en"}
	if conv.turn == 0 {
		inner[2] = []interface{}{"", "", "", nil, nil, nil, nil, nil, nil, ""}
	} else {
		// 续接：[cid, rid, rcid(登录)/""(匿名), null×6, tok26]
		inner[2] = []interface{}{conv.cid, conv.rid, conv.rcid,
			nil, nil, nil, nil, nil, nil, conv.tok26}

	}
	inner[6] = []interface{}{0}
	inner[7] = 1
	inner[10] = 1
	inner[11] = 0
	inner[17] = []interface{}{[]interface{}{conv.turn}}
	inner[18] = 0
	inner[27] = 1
	inner[30] = []interface{}{4}
	inner[41] = []interface{}{1}
	inner[53] = 0
	reqUUID := uuid.NewString()
	inner[59] = reqUUID
	inner[61] = []interface{}{}
	inner[68] = 1
	mode := mc.wireMode(conv.isLogin) // 匿名续接也带 /app 拿的 session cookie，不能拿 cookie 非空判登录
	inner[79] = mode
	tw := mc.thinkWire()
	inner[80] = tw
	inner[91] = 0
	inner[96] = 0
	if tw != thinkingNormal {
		inner[96] = 1
	}
	applyTaskSessionSlots(inner, mc, conv.isLogin)
	// KDNZr 网页分支带上 inner[49]=40 会丢失已复制历史（4 Hydrogen / Auto / 4 Neon 实测均如此）；
	// 非专用媒体工具模型在分支及其后续续接中去掉 inner[49] 即可保留分支上下文。
	if (branched || conv.branched) && mc.Tool == 0 {
		inner[49] = nil
	}
	conv.taskSession = inner[49] == 40

	innerJSON, _ := json.Marshal(inner)
	outerJSON, _ := json.Marshal([]interface{}{nil, string(innerJSON)})

	buildBody := func(at string) string {
		form := url.Values{}
		form.Set("f.req", string(outerJSON))
		if at != "" {
			form.Set("at", at)
		}
		return form.Encode()
	}
	body := buildBody(xsrf)

	modelHeader := buildModelHeader(mc.HexID, mode, mc.thinkWire(), uuid.NewString())
	sessionHeader := fmt.Sprintf(`["%s",1]`, reqUUID)
	geminiHeaders := buildGeminiHeaders(conv.cookie, conv.sapisid, mc.HexID)
	setAuthUserHeaders(geminiHeaders, conv.authuser)
	geminiHeaders["x-goog-ext-525001261-jspb"] = modelHeader
	geminiHeaders["x-goog-ext-525005358-jspb"] = sessionHeader

	reqid := time.Now().UnixNano() % 1000000
	endpoint := fmt.Sprintf(
		"%s/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?bl=%s&hl=en&_reqid=%d&rt=c",
		geminiBase(conv.authuser), currentBL(proxyURL), reqid)

	tracker := &deltaTracker{}
	rtracker := &deltaTracker{reasoning: true}
	var fabGate *toolFenceGate
	var fabTracker *deltaTracker
	modelSwitched := branched && (conv.modelHex == "" || conv.modelHex != mc.HexID || conv.modelMode != mc.Mode)
	strictCheck := strictLineCheckForRequest(mc, func() int64 { return conv.accountID }, conv.turn > 0 && !modelSwitched, conv.reqExclude, conv.reqSameAcctRetriesLeft)
	var lineCB func(string) error
	if onDelta != nil || onReasoning != nil || strictCheck != nil || conv.reqHasTools {
		lineCB = func(line string) error {
			if strictCheck != nil {
				if err := strictCheck(line); err != nil {
					return err
				}
			}
			// 出错话术在吐给客户端之前拦下，中断读取走重试（见 gemini.go 同一处）。
			if failureReplyInLine(line) {
				return errUpstreamFailureReply
			}
			if onReasoning != nil {
				if r := reasoningInLine(line); r != "" {
					if d := rtracker.Push(r); d != "" {
						onReasoning(d)
					}
				}
			}
			if onDelta == nil && fabGate == nil {
				return nil
			}
			for _, t := range renderedTextsInLine(line, false) {
				var d string
				if onDelta != nil {
					d = tracker.Push(t)
					if d != "" {
						onDelta(d)
					}
				} else if fabTracker != nil {
					d = fabTracker.Push(t)
				}
				if fabGate != nil && d != "" {
					fabGate.Push(d)
					if fabGate.Truncated() {
						return errFabricatedTurn
					}
				}
			}
			return nil
		}
	}

	ctx := conv.reqCtx
	if ctx == nil {
		ctx = context.Background()
	}
	attempts := rtCfg().RetryAttempts
	if attempts < 1 {
		attempts = 1
	}
	t0 := time.Now()
	var lastErr error
	xsrfRetried := false
	for attempt := 0; attempt < attempts; attempt++ {
		if err := ctx.Err(); err != nil {
			lastErr = err
			break
		}
		if conv.reqHasTools {
			fabGate = newToolFenceGate(func(string) {})
			if onDelta == nil {
				fabTracker = &deltaTracker{}
			}
		}
		conv.preUpstream = false
		statusCode, raw, ttfb, setCookie, err := doGeminiRequestFn(ctx, endpoint, body, geminiHeaders, proxyURL, lineCB)
		if len(setCookie) > 0 && conv.cookie != "" {
			if merged := mergeSetCookie(conv.cookie, setCookie); merged != conv.cookie {
				conv.cookie = merged
				if conv.isLogin && conv.accountID > 0 {
					updateAccountCookie(conv.accountID, merged)
				}
			}
		}
		fabricatedCut := errors.Is(err, errFabricatedTurn)
		if fabricatedCut {
			err = nil
			logf("[conv] 检测到工具调用后模型开始伪造后续轮次，已提前掐断上游流（turn=%d context_file=%v raw %d 字节）",
				conv.turn, conv.usedContextFile, len(raw))
		}
		// 降级：同一个号重试还是降级，直接交给上层（见 gemini.go 同一处）。
		var mde *ModelDowngradedError
		if errors.As(err, &mde) {
			if branched && tracker.emitted == "" && rtracker.emitted == "" {
				maybeAutoDeleteConv(conv)
			}
			return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID,
				UpstreamModel: mde.Reported, TotalMs: time.Since(t0).Milliseconds(),
				Emitted: tracker.emitted, EmittedReasoning: rtracker.emitted}, err
		}
		if err == nil && statusCode == 400 && isXSRFError(string(raw)) && conv.isLogin && conv.cookie != "" && !xsrfRetried &&
			tracker.emitted == "" && rtracker.emitted == "" {
			xsrfRetried = true
			invalidateXSRF(conv.cookie)
			tok, xerr := convXSRF(conv, proxyURL)
			if xerr == nil {
				xsrf = tok
				body = buildBody(tok)
				geminiHeaders = buildGeminiHeaders(conv.cookie, conv.sapisid, mc.HexID)
				setAuthUserHeaders(geminiHeaders, conv.authuser)
				geminiHeaders["x-goog-ext-525001261-jspb"] = modelHeader
				geminiHeaders["x-goog-ext-525005358-jspb"] = sessionHeader
				attempt--
				continue
			}
			// 仅在 attempt==0 且 400 XSRF 被拒（上游尚未消费本轮）时标记 preUpstream，
			// 允许上层安全故障切换；若之前尝试已进上游则绝不可复活旧 head。
			if branched {
				maybeAutoDeleteConv(conv)
			}
			if attempt == 0 {
				conv.preUpstream = true
			}
			return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, xerr
		}
		if err != nil || statusCode != 200 || !hasContentFrame(string(raw)) {
			if err == nil && statusCode == 200 {
				lastErr = &emptyContentFrameError{
					AccountID: conv.accountID,
					RawLen:    len(raw),
					Code:      extractBardErrorCode(string(raw)),
					Turn:      conv.turn,
				}
			} else if err != nil {
				lastErr = err
			} else {
				lastErr = fmt.Errorf("upstream HTTP %d: %s", statusCode, truncate(string(raw), 160))
			}
			if ctx.Err() != nil {
				lastErr = ctx.Err()
				break
			}
			// 出错话术与 1095 账号级限流都跟代理出口无关，不记进代理健康度（避免误熔断健康代理）
			var eceCheck *emptyContentFrameError
			is1095 := errors.As(lastErr, &eceCheck) && eceCheck.Code == "1095"
			if pickedOK && !errors.Is(err, errUpstreamFailureReply) && !is1095 {
				recordProxyResult(p.ID, false, lastErr.Error())
			}
			if tracker.emitted != "" || rtracker.emitted != "" {
				break
			}
			if !retryAfterTimeout(err) {
				logf("上游超时，retry_on_timeout 关着，不再重试: %v", err)
				break
			}
			var ece *emptyContentFrameError
			// 1095（BAS_THROTTLE_OVER_LIMIT）统一交由外层 callGeminiConv 在释放出口 slot 后执行分层退避或快速切号，
			// 避免占着并发槽位做长退避或在已限流号上 2s 间隔无效连撞。
			// Hermes 后台 sidecar 遇到 1095 同样立刻止损：标 preUpstream=true 保住主会话 c_main、记账号冷却并释放槽位。
			if errors.As(lastErr, &ece) && ece.Code == "1095" && (mc.PinAccountID == 0 || conv.sidecarBaseKey != "") {
				if attempt == 0 && !branched {
					conv.preUpstream = true
				}
				if conv.sidecarBaseKey != "" {
					dur := markAccountThrottled(conv.accountID)
					logf("[conv] 后台 sidecar 账号 #%d 触发 1095 限流（冷却 %s），立即止损并保留主会话 %s",
						conv.accountID, dur, conv.cid)
				}
				break
			}
			if attempt < attempts-1 {
				if errors.Is(err, errUpstreamFailureReply) || errors.As(lastErr, &ece) {
					logf("retry %d/%d: %v", attempt+1, attempts, lastErr)
				}
				if !sleepWithCtx(ctx, time.Duration(rtCfg().RetryDelaySec)*time.Second) {
					lastErr = ctx.Err()
					break
				}
			}
			continue
		}
		// 非流式没有 lineCB，在这里补判出错话术。续接状态还没回填，重发仍接在上一轮后面。
		if hasFailureReply(string(raw)) {
			lastErr = errUpstreamFailureReply
			if tracker.emitted != "" || rtracker.emitted != "" {
				break
			}
			if attempt < attempts-1 {
				logf("retry %d/%d: %v", attempt+1, attempts, lastErr)
				if !sleepWithCtx(ctx, time.Duration(rtCfg().RetryDelaySec)*time.Second) {
					lastErr = ctx.Err()
					break
				}
			}
			continue
		}
		// 成功：回填续接状态。
		cid, rid, rcid, tok26 := parseConvIDs(string(raw))
		if branched && cid != conv.cid {
			return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, fmt.Errorf("网页分支续接未使用已复制的会话")
		}
		if cid != "" {
			conv.cid = cid
		}
		if rid != "" {
			conv.rid = rid
		}
		if rcid != "" {
			conv.rcid = rcid
		}
		conv.tok26 = tok26 // 每轮更新（可能为空）
		conv.turn++
		conv.modelHex = mc.HexID
		conv.modelMode = mc.Mode
		conv.thinkWire = mc.thinkWire()
		if pickedOK {
			recordProxyResult(p.ID, true, "")
		}
		if conv.isLogin && conv.accountID > 0 {
			noteAccountThrottleRecovered(conv.accountID)
		}
		result := &StreamResult{
			Emitted:           tracker.emitted,
			EmittedReasoning:  rtracker.emitted,
			Raw:               string(raw),
			Reasoning:         extractReasoning(string(raw)),
			UpstreamModel:     extractUpstreamModel(string(raw)),
			ProxyID:           p.ID,
			ProxyName:         p.Name,
			AccountID:         conv.accountID,
			TTFBMs:            ttfb,
			TotalMs:           time.Since(t0).Milliseconds(),
			FabricatedTurnCut: fabricatedCut,
			TaskSession:       conv.taskSession,
		}
		if conv.turn > 1 && conv.isLogin && conv.accountID > 0 && (mc.Mode == 3 || mc.Mode == 8) && !modelDowngraded(mc, result.UpstreamModel) {
			noteAccountQuotaSpend(conv.accountID, quotaOptimisticContTurn)
		}
		if !fabricatedCut {
			fetchUnrequestedMedia(mc, result, conv.cookie, conv.sapisid, xsrf, proxyURL, conv.authuser)
		}
		return result, nil
	}
	if branched {
		maybeAutoDeleteConv(conv)
	}
	return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, lastErr
}

// callGeminiConv 是多轮开启时的入口：按历史前缀识别续接。
//   - 命中已知历史前缀 → 发全部新增消息（user 或 tool 结果），历史留服务端。
//   - 没命中 → 新建会话，首轮发全量拼接的历史（含 tools 指令，把当前上下文交给服务端）。
//
// 工具结果和图片只发送新增部分。无登录态的会话不能引用图片，改用登录号建会话。
func callGeminiConv(messages []map[string]interface{}, mc ModelConfig,
	tools []map[string]interface{}, toolChoice interface{},
	onDelta, onReasoning func(string), options ...conversationOptions) (string, []ToolCall, *StreamResult, error) {
	messages = normalizeConversationMessages(messages)
	var opt conversationOptions
	if len(options) > 0 {
		opt = options[0]
	}
	scope := convScopeKey(mc, tools, toolChoice, opt.requestScope)
	declaredTools := declaredToolNameSet(tools)
	prefixKeys := convPrefixKeysWithTools(messages, scope, opt.normalizeToolIDs, declaredTools)
	conv, prefixLen, flight, releaseFlight := convTakeForCallWithSidecar(prefixKeys, mc, opt.ctx, func(idx int) bool {
		return idx < len(messages) && detectHermesSidecar(messages[idx:]) != sidecarNone
	}, func(idx int, st *convState) bool {
		return (st == nil || st.sidecarBaseKey == "") && idx < len(messages) && isOrphanedMultiTurnSidecar(messages[idx:])
	})
	handedOff := false
	defer func() {
		if !handedOff {
			releaseFlight()
		}
	}()
	if conv != nil && conv.archived && (conv.taskSession || mc.TaskSession) {
		logf("[conv] 旧轮次或目标模型属于 Task Session（命中 turn=%d prefix=%d/%d cid=%s srcTask=%v dstTask=%v），避免 Task 分支失忆改为新建会话重发历史",
			conv.turn, prefixLen, len(messages), conv.cid, conv.taskSession, mc.TaskSession)
		releaseFlight()
		conv, prefixLen = nil, 0
	}
	if conv != nil && conv.archived && conv.isLogin && conv.accountID > 0 && mc.PinAccountID == 0 {
		mode := effectiveStrictModelMode(rtCfg())
		if mode != strictModeOff && isAccountCoolingForModel(conv.accountID, mc) {
			if mode == strictModeStrict || hasSufficientAlternateAccount(mc, conv.accountID, nil) {
				logf("[conv] 归档分支原账号 #%d 在 %s 上处于降级冷却，跳过无效分支直接切换健康账号重建会话",
					conv.accountID, mc.Upstream)
				releaseFlight()
				conv, prefixLen = nil, 0
			}
		}
	}
	if conv != nil && !conv.isLogin && containsConversationImage(messages[prefixLen:]) {
		releaseFlight()
		conv, prefixLen = nil, 0
	}
	fresh := conv == nil
	pending, err := collectImages(messages[prefixLen:], "")
	if err != nil {
		if !fresh && !conv.archived {
			convRestoreIfAbsent(prefixKeys[prefixLen-1], conv)
		}
		return "", nil, nil, &attachmentInputError{err}
	}

	var parent convState
	var sidecarBaseKey string
	var sidecarKind hermesSidecarKind
	if !fresh {
		parent = *conv
	}
	currSessionMeta := extractSessionMeta(messages)
	var prompt, latest string
	hasTools := hasToolsForPrompt(tools, toolChoice)
	if fresh {
		// 首轮带上 tools 指令：模型要靠它知道怎么吐 tool_call 围栏，续接轮不再重发
		//（指令已在服务端首轮历史里）。
		prompt, _ = messagesToPrompt(messages, tools, toolChoice)
		latest = latestContextForFile(messages, rtCfg().MaxPromptBytes)
		logf("[conv] 新会话，首轮发 %d 字节（tools=%d）", len(prompt), len(tools))
	} else {
		delta := messages[prefixLen:]
		prompt = buildPrompt(delta, nil, nil)
		if !conv.archived {
			if conv.sidecarBaseKey != "" {
				sidecarBaseKey = conv.sidecarBaseKey
				sidecarKind = conv.sidecarKind
			} else if kind := detectHermesSidecar(delta); kind != sidecarNone {
				prevClose := conv.sidecarClose
				sidecarBaseKey = prefixKeys[prefixLen-1]
				sidecarKind = kind
				conv.sidecarBaseKey = sidecarBaseKey
				conv.sidecarKind = kind
				conv.sidecarClose = ""
				prompt, conv.bgReviewHash = rewriteHermesSidecarPrompt(kind, prompt, conv.bgReviewHash)
				// If a prior sidecar ended mid-tool_call before this new sidecar started,
				// close that dangling tool turn first so the model does not stay confused.
				if strings.HasSuffix(prevClose, ":tool_pending") {
					if notice := sidecarResumeNotice(prevClose); notice != "" {
						prompt = notice + "\n\n" + prompt
					}
				}
			}
		}
		if sysDiff := systemContextDiff(conv.sessionMeta, currSessionMeta); sysDiff != "" {
			if prompt != "" {
				prompt = sysDiff + "\n\n" + prompt
			} else {
				prompt = sysDiff
			}
		}
		if sidecarBaseKey == "" && conv.sidecarClose != "" {
			if notice := sidecarResumeNotice(conv.sidecarClose); notice != "" {
				if prompt != "" {
					prompt = notice + "\n\n" + prompt
				} else {
					prompt = notice
				}
			}
			conv.sidecarClose = ""
		}
		if sidecarBaseKey == "" && hasTools {
			if !parent.updated.IsZero() && time.Since(parent.updated) >= convIdleToolReminderThreshold {
				if prompt != "" {
					prompt = prompt + "\n\n" + idleToolResumeReminder
				} else {
					prompt = idleToolResumeReminder
				}
			}
		}
		latest = latestContextForFile(delta, rtCfg().MaxPromptBytes)
		logf("[conv] 续接命中 turn=%d，只发 %d 字节（新增 %d 条消息，历史留服务端）", conv.turn, len(prompt), len(delta))
	}

	// strict_model 换号只对新会话做：续接的会话绑死在原来的号上，降级了只记冷却、
	// 报错作废这路会话，客户端重试时当新会话全量重发，自然挑到别的号。
	exclude := map[int64]bool{}
	var res *StreamResult
	if !fresh && sidecarBaseKey != "" && opt.ctx != nil && opt.ctx.Done() != nil {
		// If the client already cancelled before we even hit upstream, restore baseKey cleanly
		// (do not restore a dead transient rev1Key that Hermes will never retry).
		if err = opt.ctx.Err(); err != nil {
			if prefixKeys[prefixLen-1] == sidecarBaseKey {
				convRestoreIfAbsent(prefixKeys[prefixLen-1], &parent)
			}
			return "", nil, &StreamResult{}, err
		}
		// Decouple Hermes sidecar upstream execution from client cancellation: when Hermes
		// preempts a running background review because the user sent a new live message,
		// return immediately to Hermes while letting this single in-flight upstream turn
		// finish in the background so baseKey advances cleanly on c_main (preserving the
		// warm prompt cache instead of forcing a full-history cold start).
		type sidecarTurnResult struct {
			res *StreamResult
			err error
		}
		detachCtx, detachCancel := context.WithTimeout(context.Background(), sidecarDetachTimeout)
		var clientMu sync.Mutex
		clientGone := false
		finished := false
		safeOnDelta := onDelta
		if onDelta != nil {
			orig := onDelta
			safeOnDelta = func(s string) {
				clientMu.Lock()
				defer clientMu.Unlock()
				if !clientGone {
					orig(s)
				}
			}
		}
		safeOnReasoning := onReasoning
		if onReasoning != nil {
			orig := onReasoning
			safeOnReasoning = func(s string) {
				clientMu.Lock()
				defer clientMu.Unlock()
				if !clientGone {
					orig(s)
				}
			}
		}
		doneCh := make(chan sidecarTurnResult, 1)
		consumedKey := prefixKeys[prefixLen-1]
		go func() {
			defer func() {
				if rec := recover(); rec != nil {
					logf("[conv] 后台 sidecar (%s) 执行 panic 已拦截: %v", sidecarKind, rec)
					clearConvTransient(conv)
					panicErr := fmt.Errorf("sidecar turn panic: %v", rec)
					clientMu.Lock()
					if clientGone {
						clientMu.Unlock()
						finalizeDetachedSidecar(conv, &parent, sidecarBaseKey, sidecarKind, currSessionMeta, consumedKey, tools, flight, releaseFlight, &StreamResult{}, panicErr)
						detachCancel()
						return
					}
					finished = true
					clientMu.Unlock()
					doneCh <- sidecarTurnResult{res: &StreamResult{}, err: panicErr}
				}
			}()
			conv.reqCtx = detachCtx
			conv.reqLatest = latest
			conv.reqHasTools = hasTools
			conv.reqExclude = exclude
			conv.reqSameAcctRetriesLeft = 0
			r, e := runConversationTurn(prompt, mc, conv, pending, safeOnDelta, safeOnReasoning)
			conv.reqCtx = nil
			conv.reqLatest = ""
			conv.reqHasTools = false
			conv.reqExclude = nil
			conv.reqSameAcctRetriesLeft = 0
			clientMu.Lock()
			if clientGone {
				clientMu.Unlock()
				finalizeDetachedSidecar(conv, &parent, sidecarBaseKey, sidecarKind, currSessionMeta, consumedKey, tools, flight, releaseFlight, r, e)
				detachCancel()
				return
			}
			finished = true
			clientMu.Unlock()
			doneCh <- sidecarTurnResult{res: r, err: e}
		}()
		select {
		case out := <-doneCh:
			detachCancel()
			res, err = out.res, out.err
		case <-opt.ctx.Done():
			clientMu.Lock()
			if finished {
				clientMu.Unlock()
				out := <-doneCh
				detachCancel()
				res, err = out.res, out.err
			} else {
				clientGone = true
				handedOff = true
				clientMu.Unlock()
				if flight != nil {
					convMu.Lock()
					flight.ctx = detachCtx
					convMu.Unlock()
				}
				logf("[conv] 客户端中断了后台 sidecar (%s)，转为后台解耦收尾以保住会话 %s", sidecarKind, parent.cid)
				return "", nil, &StreamResult{}, opt.ctx.Err()
			}
		}
	} else {
		hardExclude := cloneIDSet(exclude)
		sameAcctRetries := map[int64]int{}
		passThroughRetried := map[int64]bool{}
		sameThrottleRetries := 0
		poolThrottleRetries := 0
		totalThrottleSleeps := 0
		retryAccountID := int64(0)
		nonThrottleTries := 0
		waveTries := 0
		had1095InWave := false
		totalAttempts := 0
		usedLoginAccount := !fresh && conv != nil && conv.accountID > 0
		tryWavePoolBackoff := func() (bool, error) {
			if !had1095InWave || poolThrottleRetries >= len(throttleAllPoolBackoffs) || totalThrottleSleeps >= 3 {
				return false, nil
			}
			if hasEligibleAccountForModel(mc, exclude, hardExclude) || !hasEligibleAccountForModel(mc, hardExclude, hardExclude) {
				return false, nil
			}
			wait := jitteredThrottleWait(throttleAllPoolBackoffs[poolThrottleRetries])
			poolThrottleRetries++
			totalThrottleSleeps++
			logf("[conv] 其余备号不可用且前序账号触发 1095 限流，释放出口等待 %s 后重试 (%d/%d)",
				wait.Round(100*time.Millisecond), poolThrottleRetries, len(throttleAllPoolBackoffs))
			if !throttleSleepFn(opt.ctx, wait) {
				return false, opt.ctx.Err()
			}
			exclude = cloneIDSet(hardExclude)
			retryAccountID = 0
			waveTries = 0
			had1095InWave = false
			return true, nil
		}
		for nonThrottleTries < maxCookieTries {
			if fresh {
				conv = &convState{}
				// 有 cookie 池就用登录号（能力更全），否则匿名（首轮就地拿 session cookie）。
				// 图片必须使用登录号；挑号会更新 last_used_at，匿名优先时不预占。
				if !anonFirstEligible(mc, len(pending) > 0) {
					var a *CookieAccount
					var perr error
					if retryAccountID > 0 {
						if cand := accountByID(retryAccountID); cand != nil && cand.Status == "enabled" && !exclude[cand.ID] {
							a = cand
						}
						retryAccountID = 0
					}
					if a == nil {
						a, _, perr = pickAccountForModel(mc, exclude)
					}
					if perr != nil {
						// 换号时已经没号可挑：上一个号是取不到 XSRF 或空内容帧，就报它，别说成降级；
						// 若开启 fallback_anon 且模型允许回落匿名（无附件），则继续走下方 a==nil 匿名兜底。
						var unusable *convAccountUnusableError
						if totalAttempts > 0 && errors.As(err, &unusable) {
							if rtCfg().FallbackAnon && modelCanFallbackAnon(mc) && len(pending) == 0 {
								perr = nil
							} else {
								break
							}
						}
					}
					if perr != nil {
						var prevECE *emptyContentFrameError
						if totalAttempts > 0 && errors.As(err, &prevECE) {
							break
						}
						var last *ModelDowngradedError
						if totalAttempts > 0 && errors.As(err, &last) {
							// 换号时已经没号可挑：报上一个号真实的降级，补上解冻时间
							var mdePerr *ModelDowngradedError
							if errors.As(perr, &mdePerr) {
								last.RetryAfter = mdePerr.RetryAfter
							}
							break
						}
						return "", nil, &StreamResult{}, perr
					}
					if a == nil {
						if usedLoginAccount && (!rtCfg().FallbackAnon || !modelCanFallbackAnon(mc)) {
							break
						}
						if !modelCanFallbackAnon(mc) {
							return "", nil, &StreamResult{}, fmt.Errorf("%s requires a signed-in Google account cookie", mc.Upstream)
						}
						if mc.DefaultThinking {
							mc.ThinkWire = thinkingNormal
							mc.Thinking = false
							mc.DefaultThinking = false
						}
					} else {
						conv.cookie = a.Cookie
						conv.sapisid = extractSAPISID(a.Cookie)
						conv.isLogin = true
						conv.accountID = a.ID
						conv.authuser = a.AuthUser
						conv.proxyID = a.ProxyID
						usedLoginAccount = true
					}
				}
			}
			if len(pending) > 0 && !conv.isLogin {
				return "", nil, nil, &attachmentInputError{errors.New("image input needs an available Google account cookie")}
			}
			sameLeft := 0
			if fresh && conv != nil && conv.accountID > 0 && effectiveStrictModelMode(rtCfg()) != strictModeOff && !isAccountCoolingForModel(conv.accountID, mc) {
				if left := maxSameAccountDowngradeRetries - sameAcctRetries[conv.accountID]; left > 0 {
					sameLeft = left
				}
			}
			conv.reqCtx = opt.ctx
			conv.reqLatest = latest
			conv.reqHasTools = hasTools
			if fresh {
				conv.reqArchiveMsgs = messages
				conv.reqArchiveTools = tools
				conv.reqArchiveToolChoice = toolChoice
			} else {
				// 续接轮次可能拼入了 sysDiff / idleToolResumeReminder / sidecar 改写，
				// 不直接用原始 delta 覆写 prompt，走 prompt 尾部裁剪保留全部控制信息。
				conv.reqArchiveMsgs = nil
				conv.reqArchiveTools = nil
				conv.reqArchiveToolChoice = nil
			}
			conv.reqExclude = exclude
			conv.reqSameAcctRetriesLeft = sameLeft
			res, err = runConversationTurn(prompt, mc, conv, pending, onDelta, onReasoning)
			totalAttempts++
			if conv != nil && conv.accountID > 0 {
				usedLoginAccount = true
			}
			conv.reqCtx = nil
			conv.reqLatest = ""
			conv.reqHasTools = false
			conv.reqArchiveMsgs = nil
			conv.reqArchiveTools = nil
			conv.reqArchiveToolChoice = nil
			conv.reqExclude = nil
			conv.reqSameAcctRetriesLeft = 0
			// 新会话的号取不到 XSRF（convXSRF 里已记过失败）：排除它，换下一个号。
			var unusable *convAccountUnusableError
			if fresh && errors.As(err, &unusable) && unusable.AccountID > 0 {
				retryAccountID = 0
				exclude[unusable.AccountID] = true
				hardExclude[unusable.AccountID] = true
				if ok, serr := tryWavePoolBackoff(); serr != nil {
					err = serr
					break
				} else if ok {
					continue
				}
				nonThrottleTries++
				continue
			}
			// 续接轮次在进入上游前发现绑定账号已失效或被停用（尚未向客户端吐出任何字节）：
			// 直接排除死号、在同一请求内无缝切到池中其它健康账号新建会话重发完整历史，避免给客户端抛 502。
			if !fresh && sidecarBaseKey == "" && mc.PinAccountID == 0 && conv != nil && conv.preUpstream &&
				(res == nil || (res.Emitted == "" && res.EmittedReasoning == "")) &&
				(opt.ctx == nil || opt.ctx.Err() == nil) &&
				errors.As(err, &unusable) &&
				(xsrfErrBlamesCookie(unusable.Err) || errors.Is(err, errConvAccountDisabled)) {
				if unusable.AccountID > 0 {
					exclude[unusable.AccountID] = true
					hardExclude[unusable.AccountID] = true
				}
				fullPending, perr := collectImages(messages, "")
				if perr != nil {
					releaseFlight()
					return "", nil, nil, &attachmentInputError{perr}
				}
				logf("[conv] 续接账号 #%d 不可用（%v），自动切换健康账号新建会话重发历史", unusable.AccountID, unusable.Err)
				releaseFlight()
				releaseFlight = func() {}
				flight = nil
				pending = fullPending
				prompt, _ = messagesToPrompt(messages, tools, toolChoice)
				latest = latestContextForFile(messages, rtCfg().MaxPromptBytes)
				fresh = true
				prefixLen = 0
				parent = convState{}
				conv = nil
				nonThrottleTries++
				continue
			}
			// 归档分支 KDNZr 失败（例如原网页会话已被手动删除或瞬时错误，且尚未向客户端吐字）：
			// 在同一请求内平滑回退为新建会话重发历史，不把陈旧锚点变成 502。
			var branchErr *convBranchError
			if !fresh && parent.archived && sidecarBaseKey == "" &&
				(res == nil || (res.Emitted == "" && res.EmittedReasoning == "")) &&
				(opt.ctx == nil || opt.ctx.Err() == nil) &&
				errors.As(err, &branchErr) {
				fullPending, perr := collectImages(messages, "")
				if perr != nil {
					releaseFlight()
					return "", nil, nil, &attachmentInputError{perr}
				}
				logf("[conv] 网页分支 KDNZr 失败（%v），自动回退为新建会话重发历史", branchErr.Err)
				releaseFlight()
				releaseFlight = func() {}
				flight = nil
				pending = fullPending
				prompt, _ = messagesToPrompt(messages, tools, toolChoice)
				latest = latestContextForFile(messages, rtCfg().MaxPromptBytes)
				fresh = true
				prefixLen = 0
				parent = convState{}
				conv = nil
				retryAccountID = 0
				nonThrottleTries++
				continue
			}
			var mde *ModelDowngradedError
			// 续接轮次原号额度见底被降级（尚未吐字）：若池里有可用备号，透明迁移到备号新建高速会话重发历史。
			if !fresh && sidecarBaseKey == "" && mc.PinAccountID == 0 &&
				(res == nil || (res.Emitted == "" && res.EmittedReasoning == "")) &&
				(opt.ctx == nil || opt.ctx.Err() == nil) &&
				errors.As(err, &mde) && mde.AccountID > 0 {
				mode := effectiveStrictModelMode(rtCfg())
				canMigrate := mode == strictModeStrict || (mode == strictModeAuto && hasSufficientAlternateAccount(mc, mde.AccountID, exclude))
				if canMigrate {
					markDowngraded(mde.AccountID, mc)
					exclude[mde.AccountID] = true
					hardExclude[mde.AccountID] = true
					fullPending, perr := collectImages(messages, "")
					if perr != nil {
						releaseFlight()
						return "", nil, nil, &attachmentInputError{perr}
					}
					logf("[conv] 续接账号 #%d 在 %s 上被降级成 %s，自动无感迁移到池内其他充足账号重建会话",
						mde.AccountID, mc.Upstream, mde.Reported)
					releaseFlight()
					releaseFlight = func() {}
					flight = nil
					if conv != nil {
						maybeAutoDeleteOrphanConv(conv)
					}
					pending = fullPending
					prompt, _ = messagesToPrompt(messages, tools, toolChoice)
					latest = latestContextForFile(messages, rtCfg().MaxPromptBytes)
					fresh = true
					prefixLen = 0
					parent = convState{}
					conv = nil
					retryAccountID = 0
					nonThrottleTries++
					continue
				}
			}
			// 新会话在调度选中的号上遇到降级：若缓存未确认该号耗尽，先同号重试至多 2 次以过滤 Google 偶发抖动，
			// 同时后台拉取 jSf9Qc；确认耗尽或重试仍降级后再冷却换号。
			// 若 auto 模式下刚确认耗尽且全池已无充足备号，则不排除该号报 429，而是以 sameLeft=0 同号放行一次。
			if fresh && (res == nil || (res.Emitted == "" && res.EmittedReasoning == "")) &&
				(opt.ctx == nil || opt.ctx.Err() == nil) &&
				errors.As(err, &mde) && mde.AccountID > 0 {
				if sameAcctRetries[mde.AccountID] < maxSameAccountDowngradeRetries &&
					!accountQuotaKnownExhausted(mde.AccountID) &&
					!isAccountCoolingForModel(mde.AccountID, mc) {
					sameAcctRetries[mde.AccountID]++
					retryAccountID = mde.AccountID
					refreshAccountQuotaAsync(mde.AccountID, true)
					if conv != nil {
						maybeAutoDeleteOrphanConv(conv)
					}
					logf("[strict_model] 账号 #%d 新会话在 %s 上被降级成 %s，先同号重试 (%d/%d)",
						mde.AccountID, mc.Upstream, mde.Reported, sameAcctRetries[mde.AccountID], maxSameAccountDowngradeRetries)
					continue
				}
				if effectiveStrictModelMode(rtCfg()) == strictModeAuto &&
					!passThroughRetried[mde.AccountID] &&
					!hasSufficientAlternateAccount(mc, mde.AccountID, exclude) {
					passThroughRetried[mde.AccountID] = true
					sameAcctRetries[mde.AccountID] = maxSameAccountDowngradeRetries
					retryAccountID = mde.AccountID
					if conv != nil {
						maybeAutoDeleteOrphanConv(conv)
					}
					continue
				}
			}
			var ece *emptyContentFrameError
			// 上游返回空内容帧（如 215B BardErrorInfo 拒绝帧）且尚未吐出任何内容：
			//
			// 当 code == "1095"（BAS_THROTTLE_OVER_LIMIT，账号级短窗限流）时采用四层策略（此时已释放出口 slot）：
			//   1. 新会话首轮且有未限流备号：0 等待挂阶梯冷却并立即切号；
			//   2. 热续接（!fresh 且 !parent.archived）：
			//      - 大上下文（usedContextFile 或历史 >= MaxPromptBytes）或无未限流备号：同号退避重试 2 次（~10s → ~20s）；
			//      - 轻上下文且有未限流备号：同号短等 1 次（~8s）；
			//      仍 1095 再挂阶梯冷却并无感迁移到健康备号（单号池或匿名续接不再原地重建）；
			//   3. 归档分支（!fresh 且 parent.archived）：有未限流备号立即切号重建，否则释放出口做全池退避重建；
			//   4. 全池账号均在限流 / 单号池首轮 / 匿名首轮：释放出口退避重试（~10s → ~20s），给滑动窗回血时间。
			if sidecarBaseKey == "" && mc.PinAccountID == 0 &&
				(res == nil || (res.Emitted == "" && res.EmittedReasoning == "")) &&
				(opt.ctx == nil || opt.ctx.Err() == nil) &&
				errors.As(err, &ece) {
				if ece.Code == "1095" {
					if !fresh {
						if !parent.archived {
							// 热续接先按上下文重量在释放出口后做同号退避重试，保护大上下文热缓存避免冷启动连锁 1095。
							schedule := throttleHeavyContBackoffs
							heavy := isHeavyConvForThrottle(conv, messages)
							probeSkip := cloneIDSet(exclude)
							if ece.AccountID > 0 {
								probeSkip[ece.AccountID] = true
							}
							if !heavy && ece.AccountID > 0 && hasUnthrottledAccountForModel(mc, probeSkip, hardExclude) {
								schedule = throttleLightContBackoffs
							}
							if sameThrottleRetries < len(schedule) {
								wait := jitteredThrottleWait(schedule[sameThrottleRetries])
								sameThrottleRetries++
								totalThrottleSleeps++
								logf("[conv] 账号 #%d 热续接触发 1095 限流（heavy=%v），释放出口等待 %s 后同号重试 (%d/%d)",
									ece.AccountID, heavy, wait.Round(100*time.Millisecond), sameThrottleRetries, len(schedule))
								if !throttleSleepFn(opt.ctx, wait) {
									err = opt.ctx.Err()
									break
								}
								continue
							}
							dur := markAccountThrottled(ece.AccountID)
							nextExclude := cloneIDSet(exclude)
							if ece.AccountID > 0 {
								nextExclude[ece.AccountID] = true
							}
							// 单号池、匿名续接或无其他可用号：同号已做完完整 10s+20s 退避，不再做无意义原地重建。
							if ece.AccountID == 0 || !hasEligibleAccountForModel(mc, nextExclude, hardExclude) {
								break
							}
							exclude[ece.AccountID] = true
							fullPending, perr := collectImages(messages, "")
							if perr != nil {
								releaseFlight()
								return "", nil, nil, &attachmentInputError{perr}
							}
							logf("[conv] 续接账号 #%d 退避后仍触发 1095 限流（冷却 %s），自动切换健康账号重建会话", ece.AccountID, dur)
							releaseFlight()
							releaseFlight = func() {}
							flight = nil
							if conv != nil {
								maybeAutoDeleteOrphanConv(conv)
							}
							pending = fullPending
							prompt, _ = messagesToPrompt(messages, tools, toolChoice)
							latest = latestContextForFile(messages, rtCfg().MaxPromptBytes)
							fresh = true
							prefixLen = 0
							parent = convState{}
							conv = nil
							sameThrottleRetries = 0
							retryAccountID = 0
							had1095InWave = true
							waveTries++
							continue
						}
						// 归档分支（parent.archived）撞 1095：有未限流备号则 0 等待切号重建；
						// 单号池或全池限流则回退为新会话并走全池退避（~10s -> ~20s），避免 0 重试直接 502。
						dur := markAccountThrottled(ece.AccountID)
						nextExclude := cloneIDSet(exclude)
						if ece.AccountID > 0 {
							nextExclude[ece.AccountID] = true
						}
						fullPending, perr := collectImages(messages, "")
						if perr != nil {
							releaseFlight()
							return "", nil, nil, &attachmentInputError{perr}
						}
						releaseFlight()
						releaseFlight = func() {}
						flight = nil
						if conv != nil {
							maybeAutoDeleteOrphanConv(conv)
						}
						pending = fullPending
						prompt, _ = messagesToPrompt(messages, tools, toolChoice)
						latest = latestContextForFile(messages, rtCfg().MaxPromptBytes)
						fresh = true
						prefixLen = 0
						parent = convState{}
						conv = nil
						sameThrottleRetries = 0
						retryAccountID = 0
						if ece.AccountID > 0 && hasUnthrottledAccountForModel(mc, nextExclude, hardExclude) {
							exclude[ece.AccountID] = true
							had1095InWave = true
							logf("[conv] 归档分支账号 #%d 触发 1095 限流（冷却 %s），立即切换备号重建会话", ece.AccountID, dur)
							waveTries++
							continue
						}
						if poolThrottleRetries < len(throttleAllPoolBackoffs) && totalThrottleSleeps < 3 {
							wait := jitteredThrottleWait(throttleAllPoolBackoffs[poolThrottleRetries])
							poolThrottleRetries++
							totalThrottleSleeps++
							logf("[conv] 归档分支账号 #%d 触发 1095 限流且无未限流备号，释放出口等待 %s 后重建会话 (%d/%d)",
								ece.AccountID, wait.Round(100*time.Millisecond), poolThrottleRetries, len(throttleAllPoolBackoffs))
							if !throttleSleepFn(opt.ctx, wait) {
								err = opt.ctx.Err()
								break
							}
							exclude = cloneIDSet(hardExclude)
							waveTries = 0
							had1095InWave = false
							continue
						}
						break
					}
					// 新会话首轮 1095：有未限流备号则 0 等待直接切号；全池限流则释放出口退避重试。
					dur := markAccountThrottled(ece.AccountID)
					nextExclude := cloneIDSet(exclude)
					if ece.AccountID > 0 {
						nextExclude[ece.AccountID] = true
					}
					if conv != nil {
						maybeAutoDeleteOrphanConv(conv)
					}
					waveCap := eligibleAccountCountForModel(mc, hardExclude, hardExclude)
					if waveCap < maxCookieTries {
						waveCap = maxCookieTries
					}
					if waveCap > maxThrottleWaveAccounts {
						waveCap = maxThrottleWaveAccounts
					}
					canTryNext := ece.AccountID > 0 && waveTries+1 < waveCap && hasUnthrottledAccountForModel(mc, nextExclude, hardExclude)
					if !canTryNext && ece.AccountID > 0 && poolThrottleRetries > 0 && waveTries+1 < waveCap {
						canTryNext = hasEligibleAccountForModel(mc, nextExclude, hardExclude)
					}
					if canTryNext {
						exclude[ece.AccountID] = true
						had1095InWave = true
						logf("[conv] 账号 #%d 首轮触发 1095 限流（冷却 %s），立即切换备号重试", ece.AccountID, dur)
						retryAccountID = 0
						waveTries++
						continue
					}
					if poolThrottleRetries < len(throttleAllPoolBackoffs) && totalThrottleSleeps < 3 {
						wait := jitteredThrottleWait(throttleAllPoolBackoffs[poolThrottleRetries])
						poolThrottleRetries++
						totalThrottleSleeps++
						logf("[conv] 全池账号均触发 1095 限流，释放出口等待 %s 后重试 (%d/%d)",
							wait.Round(100*time.Millisecond), poolThrottleRetries, len(throttleAllPoolBackoffs))
						if !throttleSleepFn(opt.ctx, wait) {
							err = opt.ctx.Err()
							break
						}
						exclude = cloneIDSet(hardExclude)
						retryAccountID = 0
						waveTries = 0
						had1095InWave = false
						continue
					}
					break
				}
				if !fresh {
					nextExclude := cloneIDSet(exclude)
					switched := false
					if ece.AccountID > 0 {
						nextExclude[ece.AccountID] = true
						nextHard := cloneIDSet(hardExclude)
						nextHard[ece.AccountID] = true
						if hasEligibleAccountForModel(mc, nextExclude, nextHard) {
							exclude[ece.AccountID] = true
							hardExclude[ece.AccountID] = true
							switched = true
						}
					}
					fullPending, perr := collectImages(messages, "")
					if perr != nil {
						releaseFlight()
						return "", nil, nil, &attachmentInputError{perr}
					}
					if switched {
						logf("[conv] 续接账号 #%d 收到空内容帧（%v），自动切换健康账号重建会话", ece.AccountID, ece)
					} else {
						logf("[conv] 续接收到空内容帧（%v），重建新会话重发历史", ece)
					}
					releaseFlight()
					releaseFlight = func() {}
					flight = nil
					if conv != nil {
						maybeAutoDeleteOrphanConv(conv)
					}
					pending = fullPending
					prompt, _ = messagesToPrompt(messages, tools, toolChoice)
					latest = latestContextForFile(messages, rtCfg().MaxPromptBytes)
					fresh = true
					prefixLen = 0
					parent = convState{}
					conv = nil
					retryAccountID = 0
					nonThrottleTries++
					continue
				}
				if ece.AccountID > 0 {
					nextExclude := cloneIDSet(exclude)
					nextExclude[ece.AccountID] = true
					nextHard := cloneIDSet(hardExclude)
					nextHard[ece.AccountID] = true
					if hasEligibleAccountForModel(mc, nextExclude, nextHard) {
						exclude[ece.AccountID] = true
						hardExclude[ece.AccountID] = true
						if conv != nil {
							maybeAutoDeleteOrphanConv(conv)
						}
						logf("[conv] 账号 #%d 首轮收到空内容帧（%v），排除本轮并切换其他账号重试", ece.AccountID, ece)
						retryAccountID = 0
						nonThrottleTries++
						continue
					}
					exclude[ece.AccountID] = true
					hardExclude[ece.AccountID] = true
					if conv != nil {
						maybeAutoDeleteOrphanConv(conv)
					}
					if ok, serr := tryWavePoolBackoff(); serr != nil {
						err = serr
						break
					} else if ok {
						continue
					}
				}
			}
			retryAccountID = 0
			if !fresh || !retryOnAnotherAccount(res, err, mc, exclude) {
				break
			}
			if errors.As(err, &mde) && mde.AccountID > 0 {
				hardExclude[mde.AccountID] = true
			}
			if ok, serr := tryWavePoolBackoff(); serr != nil {
				err = serr
				break
			} else if ok {
				continue
			}
			nonThrottleTries++
		}
	}
	if err != nil {
		superseded := sidecarBaseKey != "" && isFlightSuperseded(flight)
		if !fresh && !parent.archived && !superseded {
			var unusable *convAccountUnusableError
			accountBroken := errors.As(err, &unusable) && (xsrfErrBlamesCookie(unusable.Err) || errors.Is(err, errConvAccountDisabled))
			if conv != nil && conv.preUpstream {
				if !accountBroken {
					if conv.cid == parent.cid && conv.cookie != "" {
						parent.cookie = conv.cookie
						parent.sapisid = conv.sapisid
					}
					if sidecarBaseKey == "" || prefixKeys[prefixLen-1] == sidecarBaseKey || opt.ctx == nil || opt.ctx.Err() == nil {
						convRestoreIfAbsent(prefixKeys[prefixLen-1], &parent)
					}
					return "", nil, res, err
				}
			} else if parent.isLogin && webConversationID.MatchString(parent.cid) && strings.HasPrefix(parent.rid, "r_") {
				isCancel := errors.Is(err, context.Canceled) || (sidecarBaseKey == "" && opt.ctx != nil && errors.Is(opt.ctx.Err(), context.Canceled))
				if sidecarBaseKey != "" {
					if isCancel {
						convHandleSidecarPostUpstreamFailure(sidecarBaseKey, &parent, true)
						return "", nil, res, err
					}
				} else if !accountBroken {
					// 主线续接发往上游后失败（取消、inner[31] 出错话术、超时、断流等）：
					// parent.rid 在本轮前已稳定落盘服务端，不得丢弃或触发 autodel 误删 parent.cid；
					// 置为 archived=true 保留为不可变 KDNZr 分支锚点，下次重试直接从本轮前精确分支，
					// 避免一路退回更早轮次重传图片或重放多轮历史。
					if conv != nil && conv.cid == parent.cid && conv.cookie != "" {
						parent.cookie = conv.cookie
						parent.sapisid = conv.sapisid
					}
					parent.archived = true
					convPut(prefixKeys[prefixLen-1], &parent)
					if conv != nil && conv.cid != "" && conv.cid != parent.cid {
						maybeAutoDeleteOrphanConv(conv)
					}
					return "", nil, res, err
				}
			}
		}
		if sidecarBaseKey != "" {
			convHandleSidecarPostUpstreamFailure(sidecarBaseKey, &parent, false)
		}
		// The old head was consumed before generation; an ambiguous failure must
		// not restore it as an active head because the upstream may already have advanced.
		releaseFlight()
		if conv != nil {
			maybeAutoDeleteOrphanConv(conv)
		} else if !fresh {
			maybeAutoDeleteOrphanConv(&parent)
		}
		return "", nil, res, err
	}
	if res == nil {
		res = &StreamResult{}
	}
	text := extractResponseText(res.Raw)
	var toolCalls []ToolCall
	var dropped string
	var fabricated bool
	if len(tools) > 0 {
		text, toolCalls, dropped, fabricated = parseToolCallsFull(text)
	}
	poisoned := fabricated || res.FabricatedTurnCut
	// 文本模型被上游切去生图 / 音乐（#105）：产物附在正文后面，续接历史也按这份正文记。
	if len(res.Artifacts) > 0 {
		text = appendArtifactMarkdown(text, res.Artifacts)
	}
	if text == "" && len(toolCalls) == 0 && dropped != "" {
		if sidecarBaseKey != "" {
			convHandleSidecarPostUpstreamFailure(sidecarBaseKey, &parent, false)
		}
		releaseFlight()
		maybeAutoDeleteOrphanConv(conv)
		return "", nil, res, fmt.Errorf("upstream reply had only an unparseable tool_call block (%s; raw %d bytes)", dropped, len(res.Raw))
	}
	if text == "" && len(toolCalls) == 0 {
		if sidecarBaseKey != "" {
			convHandleSidecarPostUpstreamFailure(sidecarBaseKey, &parent, false)
		}
		releaseFlight()
		maybeAutoDeleteOrphanConv(conv)
		return "", nil, res, fmt.Errorf("upstream returned no content frame (raw %d bytes)", len(res.Raw))
	}
	// 模型在合法 tool_call 后开始伪造 [Tool result...] / 后续轮次：
	// 本轮返回的 text 与 toolCalls 已干净截断，但上游网页会话本身已被伪造内容污染或提前掐断。
	// 绝不把这条被污染的 head 放进多轮缓存（否则下一轮续接会看到假结果并再次触发幻觉雪球）；
	// 若上一轮 parent 本身是干净的，则归档 parent，供下一轮直接从干净轮次 KDNZr 分支续接。
	if poisoned {
		logf("[conv] 截断模型在 tool_call 后伪造的后续内容（保留 %d 个工具调用），丢弃本次被污染的网页会话头", len(toolCalls))
		if sidecarBaseKey != "" {
			convHandleSidecarPostUpstreamFailure(sidecarBaseKey, &parent, false)
			releaseFlight()
			maybeAutoDeleteOrphanConv(conv)
			return text, toolCalls, res, nil
		}
		if !fresh && !parent.archived && parent.isLogin && webConversationID.MatchString(parent.cid) &&
			strings.HasPrefix(parent.rid, "r_") && conv.cid == parent.cid && conv.rid != "" && conv.rid != parent.rid {
			parent.archived = true
			convPut(prefixKeys[prefixLen-1], &parent)
		}
		releaseFlight()
		maybeAutoDeleteOrphanConv(conv)
		return text, toolCalls, res, nil
	}
	// Keep an old turn only after we confirmed the upstream moved past it.
	// Never resurrect an active head after a failure or cache an anonymous anchor.
	// Background sidecar passes (e.g. Hermes skill review) advance the main session head
	// in place instead of archiving it, so the next user message appends directly to c_main.
	if sidecarBaseKey != "" {
		conv.sessionMeta = currSessionMeta
		conv.sidecarBaseKey = sidecarBaseKey
		conv.sidecarKind = sidecarKind
		conv.sidecarClose = ""
		closeTok := sidecarCloseToken(sidecarKind, len(toolCalls) > 0)
		if !convUpdateSidecarBase(sidecarBaseKey, conv, flight, closeTok) {
			// Main thread already moved on or superseded this sidecar flight; do not save
			// a dead review key and clean up c_main if it is now orphaned.
			releaseFlight()
			maybeAutoDeleteOrphanConv(conv)
			return text, toolCalls, res, nil
		}
		if len(toolCalls) == 0 || (opt.ctx != nil && opt.ctx.Err() != nil) {
			// Sidecar pass finished (or client already disconnected); Hermes discards the
			// sidecar transcript and resumes from sidecarBaseKey, so do not leave a dead key.
			return text, toolCalls, res, nil
		}
	} else if !fresh && !parent.archived && parent.isLogin && webConversationID.MatchString(parent.cid) &&
		strings.HasPrefix(parent.rid, "r_") && conv.cid == parent.cid && conv.rid != "" && conv.rid != parent.rid {
		parent.archived = true
		convPut(prefixKeys[prefixLen-1], &parent)
	}
	// Save the exact logical assistant turn, including tool calls.
	conv.sessionMeta = currSessionMeta
	conv.modelHex = mc.HexID
	conv.modelMode = mc.Mode
	conv.thinkWire = mc.thinkWire()
	keys := convPrefixKeysWithTools(conversationMessagesWithReply(messages, text, toolCalls), scope, opt.normalizeToolIDs, declaredTools)
	if len(keys) > 0 {
		convPut(keys[len(keys)-1], conv)
	}
	return text, toolCalls, res, nil
}

// finalizeDetachedSidecar completes state reconciliation for a Hermes sidecar turn
// whose HTTP client disconnected mid-stream while the upstream request finished in the background.
func finalizeDetachedSidecar(conv, parent *convState, sidecarBaseKey string, sidecarKind hermesSidecarKind,
	currSessionMeta, consumedKey string, tools []map[string]interface{}, flight *convFlight,
	releaseFlight func(), res *StreamResult, err error) {
	if err != nil {
		superseded := isFlightSuperseded(flight)
		if !parent.archived && !superseded && conv != nil && conv.preUpstream {
			var unusable *convAccountUnusableError
			if !(errors.As(err, &unusable) && (xsrfErrBlamesCookie(unusable.Err) || errors.Is(err, errConvAccountDisabled))) {
				if conv.cid == parent.cid && conv.cookie != "" {
					parent.cookie = conv.cookie
					parent.sapisid = conv.sapisid
				}
				if consumedKey == sidecarBaseKey {
					convRestoreIfAbsent(consumedKey, parent)
				}
				releaseFlight()
				return
			}
		}
		convHandleSidecarPostUpstreamFailure(sidecarBaseKey, parent, false)
		releaseFlight()
		if conv != nil {
			maybeAutoDeleteOrphanConv(conv)
		} else {
			maybeAutoDeleteOrphanConv(parent)
		}
		return
	}
	if res == nil {
		res = &StreamResult{}
	}
	text := extractResponseText(res.Raw)
	var toolCalls []ToolCall
	var fabricated bool
	if len(tools) > 0 {
		text, toolCalls, _, fabricated = parseToolCallsFull(text)
	}
	if fabricated || res.FabricatedTurnCut {
		convHandleSidecarPostUpstreamFailure(sidecarBaseKey, parent, false)
		releaseFlight()
		maybeAutoDeleteOrphanConv(conv)
		return
	}
	if len(res.Artifacts) > 0 {
		text = appendArtifactMarkdown(text, res.Artifacts)
	}
	if text == "" && len(toolCalls) == 0 {
		convHandleSidecarPostUpstreamFailure(sidecarBaseKey, parent, false)
		releaseFlight()
		maybeAutoDeleteOrphanConv(conv)
		return
	}
	conv.sessionMeta = currSessionMeta
	conv.sidecarBaseKey = sidecarBaseKey
	conv.sidecarKind = sidecarKind
	conv.sidecarClose = ""
	// Client disconnected so it will never send a follow-up tool turn; advance baseKey
	// with the appropriate closing token and do NOT store a dead transient revKey.
	closeTok := sidecarCloseToken(sidecarKind, len(toolCalls) > 0)
	updated := convUpdateSidecarBase(sidecarBaseKey, conv, flight, closeTok)
	releaseFlight()
	if !updated {
		maybeAutoDeleteOrphanConv(conv)
	}
}

// runConversationTurn is the upstream seam used by continuation regression tests.
var runConversationTurn = streamGenerateConv
