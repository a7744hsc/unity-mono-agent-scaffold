using System;
using System.Globalization;

namespace LabBridge.Core
{
    internal class GateFailure : Exception
    {
        internal readonly string Code;
        internal readonly string DiagnosticJson;

        internal GateFailure(string code, string diagnosticJson = null) : base(code)
        {
            Code = string.IsNullOrEmpty(code) ? "gate_failure" : code;
            DiagnosticJson = diagnosticJson;
        }
    }

    internal static class Guards
    {
        internal static void Require(bool condition, string code)
        {
            if (!condition)
            {
                throw new GateFailure(code);
            }
        }

        internal static bool IsSafeReason(string reason)
        {
            if (string.IsNullOrEmpty(reason) || reason.Length > 80)
            {
                return false;
            }
            for (int i = 0; i < reason.Length; i++)
            {
                char ch = reason[i];
                bool ok = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_';
                if (!ok)
                {
                    return false;
                }
            }
            return true;
        }

        internal static string SanitizeReason(string reason, string fallback)
        {
            return IsSafeReason(reason) ? reason : fallback;
        }

        internal static string FormatInt(int value)
        {
            return value.ToString(CultureInfo.InvariantCulture);
        }

        internal static string FormatLong(long value)
        {
            return value.ToString(CultureInfo.InvariantCulture);
        }

        internal static void RequireDispatchTime(JsonArgs args)
        {
            if (!args.Has("dispatch_deadline_unix_ms")) return;
            var unixEpoch = new DateTime(1970, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            long nowMs = (DateTime.UtcNow.Ticks - unixEpoch.Ticks) / 10_000;
            Require(nowMs < args.GetLong("dispatch_deadline_unix_ms"), "dispatch_deadline_expired");
        }
    }
}
