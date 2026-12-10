using System;
using System.Collections.Generic;
using System.Globalization;

namespace LabBridge.Core
{
    internal interface IReadHandler
    {
        string Read(JsonArgs args, int optionalRootsMask, int nativeDomainId);
    }

    internal interface IActionHandler
    {
        object InspectAndPrepare(JsonArgs args, int optionalRootsMask, out string inspectionJson);
        void RecheckAndDispatch(object preparedState, JsonArgs args, out string dispatchJson);
        bool PollCompletion(object preparedState, JsonArgs args, out string terminalState, out string terminalReason, out string pollJson);
        void ReleaseState(object preparedState);
    }

    internal interface IConfirmableCleanupHandler
    {
        bool ReleaseStateConfirmed(object preparedState);
    }

    internal sealed class RequestChannel
    {
        internal readonly string Name;
        internal string Scope;
        internal string ActiveId;
        internal int LastSequence;
        internal bool OutcomeUnknown;
        internal string UnknownRequestId;
        internal string LastResolvedRequestId;
        internal ManagedRequest Active;
        internal ManagedRequest Retired;

        internal RequestChannel(string name)
        {
            Name = name;
        }
    }

    internal static class ChannelRegistry
    {
        private static readonly Dictionary<string, RequestChannel> Channels = new Dictionary<string, RequestChannel>();

        internal static RequestChannel GetOrCreate(string channelName)
        {
            RequestChannel channel;
            if (!Channels.TryGetValue(channelName, out channel))
            {
                channel = new RequestChannel(channelName);
                Channels[channelName] = channel;
            }
            return channel;
        }

        internal static bool ParseRequestId(string requestId, out string scope, out int sequence)
        {
            scope = null;
            sequence = 0;
            if (requestId == null || requestId.Length != 32)
            {
                return false;
            }
            for (int i = 0; i < 32; i++)
            {
                char ch = requestId[i];
                if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f')))
                {
                    return false;
                }
            }
            ulong parsed;
            if (!ulong.TryParse(
                requestId.Substring(16),
                NumberStyles.AllowHexSpecifier,
                CultureInfo.InvariantCulture,
                out parsed) || parsed == 0UL || parsed > 2147483647UL)
            {
                return false;
            }
            scope = requestId.Substring(0, 16);
            sequence = (int)parsed;
            return true;
        }

        internal static string BuildChannelSnapshotJson()
        {
            var w = new JsonWriter(256).BeginObject();
            bool first = true;
            foreach (KeyValuePair<string, RequestChannel> kv in Channels)
            {
                RequestChannel ch = kv.Value;
                w.Key(kv.Key, first);
                first = false;
                w.BeginObject()
                    .Key("last_sequence", true).WriteInt(ch.LastSequence)
                    .Key("active_id").WriteString(ch.ActiveId)
                    .Key("outcome_unknown").WriteBool(ch.OutcomeUnknown)
                    .Key("unknown_request_id").WriteString(ch.UnknownRequestId)
                    .Key("last_resolved_request_id").WriteString(ch.LastResolvedRequestId)
                    .Key("retired_queued").WriteBool(ch.Retired != null && ch.Retired.IsQueued)
                    .EndObject();
            }
            return w.EndObject().ToString();
        }
    }
}
