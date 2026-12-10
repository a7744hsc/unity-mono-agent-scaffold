using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace LabBridge.Core
{
    internal sealed class JsonWriter
    {
        private readonly StringBuilder _sb;

        internal JsonWriter(int initialCapacity = 512)
        {
            _sb = new StringBuilder(initialCapacity);
        }

        internal JsonWriter BeginObject()
        {
            _sb.Append('{');
            return this;
        }

        internal JsonWriter EndObject()
        {
            _sb.Append('}');
            return this;
        }

        internal JsonWriter BeginArray()
        {
            _sb.Append('[');
            return this;
        }

        internal JsonWriter EndArray()
        {
            _sb.Append(']');
            return this;
        }

        internal JsonWriter Comma()
        {
            _sb.Append(',');
            return this;
        }

        internal JsonWriter Key(string name, bool first = false)
        {
            if (!first)
            {
                _sb.Append(',');
            }
            WriteString(name);
            _sb.Append(':');
            return this;
        }

        internal JsonWriter WriteNull()
        {
            _sb.Append("null");
            return this;
        }

        internal JsonWriter WriteBool(bool value)
        {
            _sb.Append(value ? "true" : "false");
            return this;
        }

        internal JsonWriter WriteNullableBool(bool? value)
        {
            if (!value.HasValue)
            {
                return WriteNull();
            }
            return WriteBool(value.Value);
        }

        internal JsonWriter WriteInt(int value)
        {
            _sb.Append(value.ToString(CultureInfo.InvariantCulture));
            return this;
        }

        internal JsonWriter WriteNullableInt(int? value)
        {
            if (!value.HasValue)
            {
                return WriteNull();
            }
            return WriteInt(value.Value);
        }

        internal JsonWriter WriteLong(long value)
        {
            _sb.Append(value.ToString(CultureInfo.InvariantCulture));
            return this;
        }

        internal JsonWriter WriteRawJson(string rawJson)
        {
            _sb.Append(string.IsNullOrEmpty(rawJson) ? "null" : rawJson);
            return this;
        }

        internal JsonWriter WriteString(string value)
        {
            if (value == null)
            {
                _sb.Append("null");
                return this;
            }
            _sb.Append('"');
            for (int i = 0; i < value.Length; i++)
            {
                char ch = value[i];
                switch (ch)
                {
                    case '"':
                        _sb.Append("\\\"");
                        break;
                    case '\\':
                        _sb.Append("\\\\");
                        break;
                    case '\b':
                        _sb.Append("\\b");
                        break;
                    case '\f':
                        _sb.Append("\\f");
                        break;
                    case '\n':
                        _sb.Append("\\n");
                        break;
                    case '\r':
                        _sb.Append("\\r");
                        break;
                    case '\t':
                        _sb.Append("\\t");
                        break;
                    default:
                        if (ch < 0x20 || (ch >= 0xD800 && ch <= 0xDFFF))
                        {
                            _sb.Append("\\u");
                            _sb.Append(((int)ch).ToString("x4", CultureInfo.InvariantCulture));
                        }
                        else
                        {
                            _sb.Append(ch);
                        }
                        break;
                }
            }
            _sb.Append('"');
            return this;
        }

        public override string ToString()
        {
            return _sb.ToString();
        }
    }

    internal sealed class JsonArgs
    {
        private const int MaxInputLength = 16384;
        private const int MaxDepth = 6;
        private const long MinInt32 = -2147483648L;
        private const long MaxInt32 = 2147483647L;

        private readonly Dictionary<string, object> _values;

        private JsonArgs(Dictionary<string, object> values)
        {
            _values = values;
        }

        internal static JsonArgs Parse(string raw)
        {
            if (string.IsNullOrEmpty(raw))
            {
                return new JsonArgs(new Dictionary<string, object>());
            }
            Guards.Require(raw.Length <= MaxInputLength, "args_json_too_large");
            int idx = 0;
            SkipWs(raw, ref idx);
            object root = ParseValue(raw, ref idx, 0);
            SkipWs(raw, ref idx);
            Guards.Require(idx == raw.Length, "args_json_trailing_tokens");
            var obj = root as Dictionary<string, object>;
            Guards.Require(obj != null, "args_json_not_object");
            return new JsonArgs(obj);
        }

        internal bool Has(string key)
        {
            return _values.ContainsKey(key) && _values[key] != null;
        }

        internal int GetInt(string key, int defaultValue = 0)
        {
            object val;
            if (!_values.TryGetValue(key, out val) || val == null)
            {
                return defaultValue;
            }
            Guards.Require(val is long, "args_json_type_mismatch");
            long num = (long)val;
            Guards.Require(num >= MinInt32 && num <= MaxInt32, "args_json_int_range");
            return (int)num;
        }

        internal long GetLong(string key, long defaultValue = 0L)
        {
            object val;
            if (!_values.TryGetValue(key, out val) || val == null)
            {
                return defaultValue;
            }
            Guards.Require(val is long, "args_json_type_mismatch");
            return (long)val;
        }

        internal bool GetBool(string key, bool defaultValue = false)
        {
            object val;
            if (!_values.TryGetValue(key, out val) || val == null)
            {
                return defaultValue;
            }
            Guards.Require(val is bool, "args_json_type_mismatch");
            return (bool)val;
        }

        internal string GetString(string key, string defaultValue = null)
        {
            object val;
            if (!_values.TryGetValue(key, out val) || val == null)
            {
                return defaultValue;
            }
            Guards.Require(val is string, "args_json_type_mismatch");
            return (string)val;
        }

        internal int[] GetIntArray(string key)
        {
            object val;
            if (!_values.TryGetValue(key, out val) || val == null)
            {
                return new int[0];
            }
            var list = val as List<object>;
            Guards.Require(list != null, "args_json_type_mismatch");
            int[] res = new int[list.Count];
            for (int i = 0; i < list.Count; i++)
            {
                Guards.Require(list[i] is long, "args_json_type_mismatch");
                long num = (long)list[i];
                Guards.Require(num >= MinInt32 && num <= MaxInt32, "args_json_int_range");
                res[i] = (int)num;
            }
            return res;
        }

        private static void SkipWs(string s, ref int idx)
        {
            while (idx < s.Length)
            {
                char ch = s[idx];
                if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')
                {
                    idx++;
                }
                else
                {
                    break;
                }
            }
        }

        private static object ParseValue(string s, ref int idx, int depth)
        {
            Guards.Require(depth <= MaxDepth, "args_json_depth_exceeded");
            SkipWs(s, ref idx);
            Guards.Require(idx < s.Length, "args_json_unexpected_eof");
            char ch = s[idx];
            if (ch == '{')
            {
                return ParseObject(s, ref idx, depth + 1);
            }
            if (ch == '[')
            {
                return ParseArray(s, ref idx, depth + 1);
            }
            if (ch == '"')
            {
                return ParseString(s, ref idx);
            }
            if (ch == 't')
            {
                Guards.Require(idx + 4 <= s.Length && s.Substring(idx, 4) == "true", "args_json_invalid_literal");
                idx += 4;
                return true;
            }
            if (ch == 'f')
            {
                Guards.Require(idx + 5 <= s.Length && s.Substring(idx, 5) == "false", "args_json_invalid_literal");
                idx += 5;
                return false;
            }
            if (ch == 'n')
            {
                Guards.Require(idx + 4 <= s.Length && s.Substring(idx, 4) == "null", "args_json_invalid_literal");
                idx += 4;
                return null;
            }
            if (ch == '-' || (ch >= '0' && ch <= '9'))
            {
                return ParseInteger(s, ref idx);
            }
            throw new GateFailure("args_json_invalid_token");
        }

        private static Dictionary<string, object> ParseObject(string s, ref int idx, int depth)
        {
            idx++; // '{'
            var dict = new Dictionary<string, object>();
            SkipWs(s, ref idx);
            Guards.Require(idx < s.Length, "args_json_unexpected_eof");
            if (s[idx] == '}')
            {
                idx++;
                return dict;
            }
            while (true)
            {
                SkipWs(s, ref idx);
                Guards.Require(idx < s.Length && s[idx] == '"', "args_json_key_expected");
                string key = ParseString(s, ref idx);
                SkipWs(s, ref idx);
                Guards.Require(idx < s.Length && s[idx] == ':', "args_json_colon_expected");
                idx++;
                object val = ParseValue(s, ref idx, depth);
                dict[key] = val;
                SkipWs(s, ref idx);
                Guards.Require(idx < s.Length, "args_json_unexpected_eof");
                if (s[idx] == '}')
                {
                    idx++;
                    return dict;
                }
                Guards.Require(s[idx] == ',', "args_json_comma_expected");
                idx++;
            }
        }

        private static List<object> ParseArray(string s, ref int idx, int depth)
        {
            idx++; // '['
            var list = new List<object>();
            SkipWs(s, ref idx);
            Guards.Require(idx < s.Length, "args_json_unexpected_eof");
            if (s[idx] == ']')
            {
                idx++;
                return list;
            }
            while (true)
            {
                list.Add(ParseValue(s, ref idx, depth));
                SkipWs(s, ref idx);
                Guards.Require(idx < s.Length, "args_json_unexpected_eof");
                if (s[idx] == ']')
                {
                    idx++;
                    return list;
                }
                Guards.Require(s[idx] == ',', "args_json_comma_expected");
                idx++;
            }
        }

        private static string ParseString(string s, ref int idx)
        {
            idx++; // '"'
            var sb = new StringBuilder();
            while (idx < s.Length)
            {
                char ch = s[idx++];
                if (ch == '"')
                {
                    return sb.ToString();
                }
                if (ch == '\\')
                {
                    Guards.Require(idx < s.Length, "args_json_unexpected_eof");
                    char esc = s[idx++];
                    switch (esc)
                    {
                        case '"': sb.Append('"'); break;
                        case '\\': sb.Append('\\'); break;
                        case '/': sb.Append('/'); break;
                        case 'b': sb.Append('\b'); break;
                        case 'f': sb.Append('\f'); break;
                        case 'n': sb.Append('\n'); break;
                        case 'r': sb.Append('\r'); break;
                        case 't': sb.Append('\t'); break;
                        case 'u':
                            Guards.Require(idx + 4 <= s.Length, "args_json_bad_unicode");
                            int code;
                            Guards.Require(
                                int.TryParse(s.Substring(idx, 4), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out code),
                                "args_json_bad_unicode");
                            sb.Append((char)code);
                            idx += 4;
                            break;
                        default:
                            throw new GateFailure("args_json_bad_escape");
                    }
                }
                else
                {
                    Guards.Require(ch >= 0x20, "args_json_control_char");
                    sb.Append(ch);
                }
            }
            throw new GateFailure("args_json_unterminated_string");
        }

        private static long ParseInteger(string s, ref int idx)
        {
            int start = idx;
            if (s[idx] == '-')
            {
                idx++;
            }
            Guards.Require(idx < s.Length && s[idx] >= '0' && s[idx] <= '9', "args_json_bad_number");
            while (idx < s.Length && s[idx] >= '0' && s[idx] <= '9')
            {
                idx++;
            }
            long value;
            Guards.Require(
                long.TryParse(s.Substring(start, idx - start), NumberStyles.Integer, CultureInfo.InvariantCulture, out value),
                "args_json_int_overflow");
            return value;
        }
    }
}
