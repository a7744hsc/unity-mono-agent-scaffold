using System;
using System.Collections.Generic;
using System.Threading;
using LabBridge.Core;
using LabBridge.Handlers;
using LabBridge.Readers;

namespace LabBridge
{
    public static class Bridge
    {
        private static readonly Dictionary<string, IReadHandler> ReadHandlers = new Dictionary<string, IReadHandler>();
        private static readonly Dictionary<string, IActionHandler> ActionHandlers = new Dictionary<string, IActionHandler>();
        private static bool _initialized;

        private static void EnsureInitialized()
        {
            if (_initialized)
            {
                return;
            }
            ReflectProbeReader.Register(ReadHandlers);
            ScaffoldStateReaders.Register(ReadHandlers);
            ScaffoldActionHandlers.Register(ActionHandlers);
            _initialized = true;
        }

        private static string EmptyActionEnvelope(
            string channel,
            string requestId,
            string state,
            string reason,
            int nativeDomainId,
            bool closed,
            bool queuedDelegate = false)
        {
            return new JsonWriter(384)
                .BeginObject()
                .Key("schema", true).WriteInt(3)
                .Key("channel").WriteString(channel ?? "")
                .Key("request_id").WriteString(requestId ?? "")
                .Key("state").WriteString(state)
                .Key("reason").WriteString(Guards.SanitizeReason(reason, "bridge_error"))
                .Key("domain_id").WriteInt(nativeDomainId)
                .Key("managed_thread_id").WriteInt(Thread.CurrentThread.ManagedThreadId)
                .Key("context_main_thread").WriteBool(false)
                .Key("snapshot_version").WriteInt(0)
                .Key("dispatch_attempts").WriteInt(0)
                .Key("guards_passed_at_dispatch").WriteBool(false)
                .Key("closed").WriteBool(closed)
                .Key("queued_delegate").WriteBool(queuedDelegate)
                .Key("late_delegate_inert").WriteBool(true)
                .Key("context_released").WriteBool(true)
                .Key("roots_released").WriteBool(true)
                .Key("dispatching").WriteBool(false)
                .Key("source").WriteNull()
                .Key("latest").WriteNull()
                .EndObject()
                .ToString();
        }

        private static string ReadErrorEnvelope(string channel, string requestId, string reason, int nativeDomainId, string debugDetail = null)
        {
            var w = new JsonWriter(256)
                .BeginObject()
                .Key("schema", true).WriteInt(3)
                .Key("channel").WriteString(channel ?? "")
                .Key("request_id").WriteString(requestId ?? "")
                .Key("status").WriteString("incomplete")
                .Key("reason").WriteString(Guards.SanitizeReason(reason, "read_gate_failure"))
                .Key("domain_id").WriteInt(nativeDomainId)
                .Key("managed_thread_id").WriteInt(Thread.CurrentThread.ManagedThreadId)
                .Key("business_writes").WriteInt(0)
                .Key("navigation_performed").WriteBool(false)
                .Key("queued_delegate").WriteBool(false)
                .Key("snapshot").WriteNull();
            if (Profile.IsOwnedDemo && !string.IsNullOrEmpty(debugDetail))
            {
                w.Key("owned_debug").WriteString(debugDetail);
            }
            return w.EndObject().ToString();
        }

        public static string Dispatch(
            string channel,
            int operation,
            string requestId,
            string argsJson,
            int ttlMs,
            int expectedVersion,
            int optionalRootsMask,
            int nativeDomainId)
        {
            EnsureInitialized();

            if (string.IsNullOrEmpty(channel))
            {
                return EmptyActionEnvelope("", requestId, "rejected", "channel_missing", nativeDomainId, false);
            }

            if (channel.StartsWith("read.", StringComparison.Ordinal))
            {
                if (operation != 0)
                {
                    return ReadErrorEnvelope(channel, requestId, "read_channel_invalid_operation", nativeDomainId);
                }
                IReadHandler reader;
                if (!ReadHandlers.TryGetValue(channel, out reader))
                {
                    return ReadErrorEnvelope(channel, requestId, "read_channel_unknown", nativeDomainId);
                }
                try
                {
                    Metadata.VerifyUnityMainThread(nativeDomainId);
                    JsonArgs parsedArgs = JsonArgs.Parse(argsJson);
                    string snapshotJson = reader.Read(parsedArgs, optionalRootsMask, nativeDomainId);
                    return new JsonWriter(snapshotJson.Length + 256)
                        .BeginObject()
                        .Key("schema", true).WriteInt(3)
                        .Key("channel").WriteString(channel)
                        .Key("request_id").WriteString(requestId ?? "")
                        .Key("status").WriteString("captured")
                        .Key("reason").WriteString("ok")
                        .Key("domain_id").WriteInt(nativeDomainId)
                        .Key("managed_thread_id").WriteInt(Thread.CurrentThread.ManagedThreadId)
                        .Key("business_writes").WriteInt(0)
                        .Key("navigation_performed").WriteBool(false)
                        .Key("queued_delegate").WriteBool(false)
                        .Key("snapshot").WriteRawJson(snapshotJson)
                        .EndObject()
                        .ToString();
                }
                catch (GateFailure gf)
                {
                    return ReadErrorEnvelope(channel, requestId, gf.Code, nativeDomainId);
                }
                catch (Exception ex)
                {
                    return ReadErrorEnvelope(channel, requestId, "read_unexpected_exception", nativeDomainId, ex.ToString());
                }
            }

            IActionHandler handler;
            if (!ActionHandlers.TryGetValue(channel, out handler))
            {
                return EmptyActionEnvelope(channel, requestId, "rejected", "action_channel_unknown", nativeDomainId, false);
            }

            RequestChannel ch = ChannelRegistry.GetOrCreate(channel);

            if (operation == 3)
            {
                if (ch.Active == null || ch.ActiveId != requestId)
                {
                    return EmptyActionEnvelope(channel, requestId, "closed", "request_not_active", nativeDomainId, true);
                }
                ManagedRequest targetReq = ch.Active;
                string closedJson = targetReq.Close(nativeDomainId);
                bool becameUnknown = targetReq.DispatchAttempts > 0 && targetReq.Outcome != "completed";
                if (targetReq.IsQueued)
                {
                    ch.Retired = targetReq;
                }
                if (becameUnknown)
                {
                    ch.OutcomeUnknown = true;
                    ch.UnknownRequestId = requestId;
                }
                ch.Active = null;
                ch.ActiveId = null;
                return closedJson;
            }

            if (operation == 4)
            {
                try
                {
                    Metadata.VerifyUnityMainThread(nativeDomainId);
                }
                catch (GateFailure gf)
                {
                    return EmptyActionEnvelope(channel, requestId, "rejected", gf.Code, nativeDomainId, false);
                }
                string rScope;
                int rSeq;
                if (!ChannelRegistry.ParseRequestId(requestId, out rScope, out rSeq))
                {
                    return EmptyActionEnvelope(channel, requestId, "rejected", "request_sequence_format", nativeDomainId, false);
                }
                if (ch.Active != null)
                {
                    return EmptyActionEnvelope(channel, requestId, "rejected", "previous_request_not_closed", nativeDomainId, false, ch.Active.IsQueued);
                }
                if (ch.Retired != null)
                {
                    if (ch.Retired.IsQueued)
                    {
                        return EmptyActionEnvelope(channel, requestId, "rejected", "delegate_still_queued", nativeDomainId, false, true);
                    }
                    ch.Retired = null;
                }
                if ((ch.OutcomeUnknown && ch.UnknownRequestId == requestId) || ch.LastResolvedRequestId == requestId)
                {
                    ch.OutcomeUnknown = false;
                    ch.UnknownRequestId = null;
                    ch.LastResolvedRequestId = requestId;
                    return EmptyActionEnvelope(channel, requestId, "resolved", "cleared_or_already_resolved", nativeDomainId, true);
                }
                return EmptyActionEnvelope(channel, requestId, "rejected", "unknown_not_in_memory", nativeDomainId, false);
            }

            if (operation == 0)
            {
                string prefix;
                int sequence;
                if (!ChannelRegistry.ParseRequestId(requestId, out prefix, out sequence))
                {
                    return EmptyActionEnvelope(channel, requestId, "rejected", "request_sequence_format", nativeDomainId, false);
                }
                if (ch.Active != null)
                {
                    return EmptyActionEnvelope(channel, requestId, "rejected", "previous_request_not_closed", nativeDomainId, false);
                }
                if (ch.OutcomeUnknown)
                {
                    return EmptyActionEnvelope(channel, requestId, "rejected", "previous_outcome_unknown", nativeDomainId, false);
                }
                if (ch.Retired != null)
                {
                    if (ch.Retired.IsQueued)
                    {
                        return EmptyActionEnvelope(channel, requestId, "rejected", "previous_delegate_pending", nativeDomainId, false, true);
                    }
                    ch.Retired = null;
                }
                if (ch.Scope != null && ch.Scope != prefix)
                {
                    return EmptyActionEnvelope(channel, requestId, "rejected", "request_scope_changed", nativeDomainId, false);
                }
                if (sequence <= ch.LastSequence)
                {
                    return EmptyActionEnvelope(channel, requestId, "rejected", "request_sequence_consumed", nativeDomainId, false);
                }
                ch.Scope = prefix;
                ch.LastSequence = sequence;
                ch.ActiveId = requestId;
                ch.Active = new ManagedRequest(channel, requestId, sequence, handler);
                return ch.Active.Inspect(argsJson, optionalRootsMask, nativeDomainId);
            }

            if (ch.Active == null || ch.ActiveId != requestId)
            {
                return EmptyActionEnvelope(channel, requestId, "rejected", "request_not_active", nativeDomainId, false);
            }

            if (operation == 1)
            {
                return ch.Active.Queue(ttlMs, expectedVersion, nativeDomainId);
            }
            if (operation == 2)
            {
                return ch.Active.Poll(nativeDomainId);
            }

            return EmptyActionEnvelope(channel, requestId, "rejected", "unsupported_operation", nativeDomainId, false);
        }
    }
}
