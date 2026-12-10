using System;
using System.Threading;

namespace LabBridge.Core
{
    internal sealed class ManagedRequest
    {
        private readonly string _channel;
        private readonly string _requestId;
        private readonly int _version;
        private readonly IActionHandler _handler;
        private JsonArgs _args;
        private object _preparedState;
        private SynchronizationContext _context;
        private AppDomain _domain;
        private int _domainId;
        private int _queuedAtTicks;
        private int _expiresAfterMs;

        private string _state = "new";
        private string _reason = "none";
        private int _dispatchAttempts;
        private bool _guardsPassedAtDispatch;
        private bool _queued;
        private bool _cancelled;
        private bool _closed;
        private bool _closedOnMainThread;
        private bool _cleanupConfirmed;
        private bool _lateDelegateInert = true;
        private bool _dispatching;
        private string _inspectionJson;
        private string _latestJson;

        internal ManagedRequest(string channel, string requestId, int sequence, IActionHandler handler)
        {
            _channel = channel;
            _requestId = requestId;
            _version = sequence;
            _handler = handler;
        }

        internal int DispatchAttempts { get { return _dispatchAttempts; } }
        internal string Outcome { get { return _state; } }
        internal bool IsQueued { get { return _queued; } }
        internal bool ClosedOnMainThread { get { return _closedOnMainThread; } }
        internal bool CleanupConfirmed { get { return _cleanupConfirmed; } }

        private bool IsExpired()
        {
            return unchecked((uint)(Environment.TickCount - _queuedAtTicks)) >= (uint)_expiresAfterMs;
        }

        private void ClearRefs(bool allowManagedCleanup = true)
        {
            if (_preparedState != null)
            {
                if (allowManagedCleanup)
                {
                    try
                    {
                        var confirmable = _handler as IConfirmableCleanupHandler;
                        if (confirmable != null)
                        {
                            _cleanupConfirmed = confirmable.ReleaseStateConfirmed(_preparedState);
                        }
                        else
                        {
                            _handler.ReleaseState(_preparedState);
                        }
                    }
                    catch
                    {
                        _cleanupConfirmed = false;
                        // Never fail teardown while releasing references.
                    }
                }
                else
                {
                    _cleanupConfirmed = false;
                }
                _preparedState = null;
            }
            _context = null;
            _domain = null;
        }

        internal string Inspect(string argsJson, int optionalRootsMask, int nativeDomainId)
        {
            _domainId = nativeDomainId;
            int managedThread = Thread.CurrentThread.ManagedThreadId;
            bool onMain = false;
            try
            {
                _context = Metadata.VerifyUnityMainThread(nativeDomainId);
                _domain = AppDomain.CurrentDomain;
                onMain = true;
                _args = JsonArgs.Parse(argsJson);
                string inspJson;
                _preparedState = _handler.InspectAndPrepare(_args, optionalRootsMask, out inspJson);
                _inspectionJson = inspJson;
                _latestJson = inspJson;
                _state = "ready";
                _reason = "none";
            }
            catch (GateFailure gf)
            {
                _state = "rejected";
                _reason = Guards.SanitizeReason(gf.Code, "inspect_gate_failure");
                _latestJson = gf.DiagnosticJson;
                ClearRefs();
            }
            catch (Exception)
            {
                _state = "failed";
                _reason = "inspect_unexpected_exception";
                ClearRefs();
            }
            return RenderEnvelope(managedThread, onMain);
        }

        internal string Queue(int ttlMs, int expectedVersion, int nativeDomainId)
        {
            int managedThread = Thread.CurrentThread.ManagedThreadId;
            bool onMain = false;
            try
            {
                SynchronizationContext currentCtx = Metadata.VerifyUnityMainThread(nativeDomainId);
                onMain = true;
                Guards.Require(!_closed && !_cancelled, "request_closed");
                Guards.Require(_state == "ready", "request_not_ready");
                Guards.Require(_domainId == nativeDomainId, "domain_mismatch");
                Guards.Require(_domain != null && ReferenceEquals(_domain, AppDomain.CurrentDomain), "domain_mismatch");
                Guards.Require(_context != null && ReferenceEquals(_context, currentCtx), "context_changed");
                Guards.Require(expectedVersion == _version, "version_mismatch");
                Guards.RequireDispatchTime(_args);
                if (ttlMs <= 0 || ttlMs > 15000)
                {
                    _state = ttlMs <= 0 ? "expired" : "rejected";
                    _reason = ttlMs <= 0 ? "ttl_expired_before_post" : "invalid_ttl_bounds";
                    ClearRefs();
                    return RenderEnvelope(managedThread, onMain);
                }
                _queuedAtTicks = Environment.TickCount;
                _expiresAfterMs = ttlMs;
                _queued = true;
                _state = "queued";
                _reason = "none";
                _context.Post(ExecutePostedDelegate, null);
            }
            catch (GateFailure gf)
            {
                _state = "rejected";
                _reason = Guards.SanitizeReason(gf.Code, "queue_gate_failure");
                ClearRefs();
            }
            catch (Exception)
            {
                _state = "failed";
                _reason = "queue_unexpected_exception";
                ClearRefs();
            }
            return RenderEnvelope(managedThread, onMain);
        }

        private void ExecutePostedDelegate(object unused)
        {
            _queued = false;
            if (_cancelled || _closed || _state != "queued")
            {
                _lateDelegateInert = true;
                ClearRefs();
                return;
            }
            if (_domain == null || !ReferenceEquals(_domain, AppDomain.CurrentDomain) ||
                _context == null || !ReferenceEquals(_context, SynchronizationContext.Current))
            {
                _state = "rejected";
                _reason = "callback_context_mismatch";
                ClearRefs();
                return;
            }
            try
            {
                Metadata.VerifyUnityMainThread(_domainId);
            }
            catch (GateFailure gf)
            {
                _state = "rejected";
                _reason = Guards.SanitizeReason(gf.Code, "callback_not_main_thread");
                ClearRefs();
                return;
            }
            if (IsExpired())
            {
                _state = "expired";
                _reason = "callback_ttl_expired";
                ClearRefs();
                return;
            }

            // Pre-dispatch recheck before incrementing _dispatchAttempts:
            // if a GateFailure occurs before actual business invocation, _dispatchAttempts remains 0 unless handler sets it.
            _dispatching = true;
            try
            {
                string dispatchJson;
                _handler.RecheckAndDispatch(_preparedState, _args, out dispatchJson);
                _guardsPassedAtDispatch = true;
                _dispatchAttempts = 1;
                _latestJson = dispatchJson;

                string termState, termReason, pollJson;
                if (_handler.PollCompletion(_preparedState, _args, out termState, out termReason, out pollJson))
                {
                    _state = termState;
                    _reason = Guards.SanitizeReason(termReason, "none");
                    if (!string.IsNullOrEmpty(pollJson))
                    {
                        _latestJson = pollJson;
                    }
                    ClearRefs();
                }
                else
                {
                    _state = "dispatched";
                    _reason = "none";
                }
            }
            catch (DispatchedHandlerFailure dhf)
            {
                _guardsPassedAtDispatch = true;
                _dispatchAttempts = 1;
                _state = "failed";
                _reason = Guards.SanitizeReason(dhf.Code, "handler_throw_after_dispatch");
                ClearRefs();
            }
            catch (GateFailure gf)
            {
                _state = "rejected";
                _reason = Guards.SanitizeReason(gf.Code, "recheck_gate_failure");
                if (gf.DiagnosticJson != null) _latestJson = gf.DiagnosticJson;
                ClearRefs();
            }
            catch (Exception)
            {
                _state = "failed";
                _reason = "recheck_unexpected_exception";
                ClearRefs();
            }
            finally
            {
                _dispatching = false;
            }
        }

        internal string Poll(int nativeDomainId)
        {
            int managedThread = Thread.CurrentThread.ManagedThreadId;
            bool onMain = false;
            try
            {
                Metadata.VerifyUnityMainThread(nativeDomainId);
                onMain = true;
                if (_state == "dispatched" && _preparedState != null)
                {
                    string termState, termReason, pollJson;
                    if (_handler.PollCompletion(_preparedState, _args, out termState, out termReason, out pollJson))
                    {
                        _state = termState;
                        _reason = Guards.SanitizeReason(termReason, "none");
                        if (!string.IsNullOrEmpty(pollJson))
                        {
                            _latestJson = pollJson;
                        }
                        ClearRefs();
                    }
                    else if (!string.IsNullOrEmpty(pollJson))
                    {
                        _latestJson = pollJson;
                    }
                }
            }
            catch (GateFailure gf)
            {
                _state = _dispatchAttempts > 0 ? "unknown" : "rejected";
                _reason = Guards.SanitizeReason(gf.Code, "poll_gate_failure");
                ClearRefs();
            }
            catch (Exception)
            {
                _state = _dispatchAttempts > 0 ? "unknown" : "failed";
                _reason = "poll_unexpected_exception";
                ClearRefs();
            }
            return RenderEnvelope(managedThread, onMain);
        }

        internal string Close(int nativeDomainId)
        {
            int managedThread = Thread.CurrentThread.ManagedThreadId;
            bool onMain = false;
            try
            {
                Metadata.VerifyUnityMainThread(nativeDomainId);
                onMain = true;
            }
            catch
            {
                onMain = false;
            }
            _closedOnMainThread = onMain;
            _cancelled = true;
            _closed = true;
            if (!onMain)
            {
                _cleanupConfirmed = false;
            }
            if (_state == "ready" || _state == "queued")
            {
                _state = "cancelled";
                _reason = "cancelled_by_close";
            }
            else if (_state == "dispatched")
            {
                _state = "unknown";
                _reason = "closed_before_completion";
            }
            ClearRefs(onMain);
            return RenderEnvelope(managedThread, onMain);
        }

        internal string RenderEnvelope(int managedThreadId, bool contextMainThread)
        {
            return new JsonWriter(512)
                .BeginObject()
                .Key("schema", true).WriteInt(3)
                .Key("channel").WriteString(_channel)
                .Key("request_id").WriteString(_requestId)
                .Key("state").WriteString(_state)
                .Key("reason").WriteString(_reason)
                .Key("domain_id").WriteInt(_domainId)
                .Key("managed_thread_id").WriteInt(managedThreadId)
                .Key("context_main_thread").WriteBool(contextMainThread)
                .Key("snapshot_version").WriteInt(_version)
                .Key("dispatch_attempts").WriteInt(_dispatchAttempts)
                .Key("guards_passed_at_dispatch").WriteBool(_guardsPassedAtDispatch)
                .Key("closed").WriteBool(_closed)
                .Key("queued_delegate").WriteBool(_queued)
                .Key("late_delegate_inert").WriteBool(_lateDelegateInert)
                .Key("context_released").WriteBool(_context == null)
                .Key("roots_released").WriteBool(_preparedState == null)
                .Key("dispatching").WriteBool(_dispatching)
                .Key("source").WriteRawJson(_inspectionJson)
                .Key("latest").WriteRawJson(_latestJson)
                .EndObject()
                .ToString();
        }
    }

    internal sealed class DispatchedHandlerFailure : Exception
    {
        internal readonly string Code;

        internal DispatchedHandlerFailure(string code) : base(code)
        {
            Code = string.IsNullOrEmpty(code) ? "handler_throw" : code;
        }
    }
}
