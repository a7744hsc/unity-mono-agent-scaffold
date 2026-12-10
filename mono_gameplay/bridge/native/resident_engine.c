#include <glib.h>
#include <gum/guminterceptor.h>
#include <string.h>

#define RAW_BUDGET_PER_OP 131072
#define MAX_READ_BYTES 524288
#define MAX_CMD_BYTES 65536
#define MAX_ARGS_BYTES 16384
#define MAX_ROOTS 8
#define MAX_OPT_ROOTS 4

typedef struct {
  guint owner_token;
  guint field_token;
  char name[56];
} RootSpec;

typedef struct {
  volatile gint lock;
  volatile gint pending;
  volatile gint raw_seen;
  guint generation;
  guint result_limit;
  guint root_count;
  guint opt_root_count;
  gint error_code;
  guint root_failure;
  guint handles_allocated;
  guint handles_freed;
  guint os_thread_id;
  guint64 started_ticks;
  guint64 finished_ticks;
  char channel[64];
  char request_id[40];
  char args_json[MAX_ARGS_BYTES];
  RootSpec roots[MAX_ROOTS];
  RootSpec opt_roots[MAX_OPT_ROOTS];
  guint result_length;
  char result[MAX_READ_BYTES];
} ReadMailbox;

typedef struct {
  volatile gint lock;
  volatile gint pending;
  volatile gint raw_seen;
  guint generation;
  gint operation;
  gint ttl_ms;
  gint expected_version;
  guint result_limit;
  guint root_count;
  guint opt_root_count;
  guint64 registered_ticks;
  gint error_code;
  guint root_failure;
  guint handles_allocated;
  guint handles_freed;
  guint os_thread_id;
  guint64 started_ticks;
  guint64 finished_ticks;
  char channel[64];
  char request_id[40];
  char args_json[MAX_ARGS_BYTES];
  RootSpec roots[MAX_ROOTS];
  RootSpec opt_roots[MAX_OPT_ROOTS];
  guint result_length;
  char result[MAX_CMD_BYTES];
} CommandMailbox;

typedef struct {
  volatile gint active;
  volatile gint inflight;
  volatile gint in_bridge;
  volatile gint stopped;
  volatile gint selected;
  volatile gint outer_matches;
  volatile gint inner_matches;
  volatile gint outer_leaves;
  volatile gint inner_leaves;
  volatile gint lifetime_loads;
  volatile gint dispatch_validated;
  volatile gint lifetime_reads;
  volatile gint lifetime_commands;
  volatile gint lifetime_handles;
  volatile gint lifetime_freed;
  guint seam_failure;
  gpointer domain;
  gpointer dispatch_method;
  char assembly_name[sizeof(BRIDGE_ASSEMBLY_NAME)];
  char assembly_mvid[sizeof(BRIDGE_ASSEMBLY_MVID)];
  gpointer outer_method;
  gpointer outer_object;
  gpointer *outer_exception;
  gpointer inner_error;
  guint selected_thread;
} EngineRuntimeState;

typedef struct {
  gint tracked;
  gint selected;
  gint cleanup_only;
} InvocationSlot;

extern EngineRuntimeState engine_state;
extern ReadMailbox read_mailbox;
extern CommandMailbox command_mailbox;

extern guint mono_method_get_token(gpointer method);
extern gpointer mono_method_get_class(gpointer method);
extern guint mono_class_get_type_token(gpointer klass);
extern gpointer mono_class_get_image(gpointer klass);
extern const char *mono_image_get_name(gpointer image);
extern const char *mono_image_get_guid(gpointer image);
extern gpointer mono_domain_get(void);
extern gint32 mono_domain_get_id(gpointer domain);
extern gpointer mono_domain_assembly_open(gpointer domain, const char *name);
extern gpointer mono_assembly_get_image(gpointer assembly);
extern gpointer mono_class_from_name(gpointer image, const char *name_space, const char *name);
extern gpointer mono_class_get_method_from_name(gpointer klass, const char *name, int param_count);
extern gpointer mono_runtime_invoke(gpointer method, void *obj, void **params, gpointer *exc);
extern gpointer mono_string_new(gpointer domain, const char *text);
extern char *mono_string_to_utf8(gpointer text);
extern void mono_free(void *ptr);
extern gpointer mono_gchandle_new_v2(gpointer obj, gboolean pinned);
extern gpointer mono_gchandle_get_target_v2(gpointer gchandle);
extern void mono_gchandle_free_v2(gpointer gchandle);
extern gboolean mono_error_ok(gpointer error);
extern gpointer mono_image_loaded(const char *name);
extern gpointer mono_unity_class_try_get_vtable(gpointer domain, gpointer klass);
extern gpointer mono_class_get_field(gpointer klass, guint32 field_token);
extern gpointer mono_field_get_parent(gpointer field);
extern guint32 mono_field_get_flags(gpointer field);
extern gpointer mono_field_get_type(gpointer field);
extern gint mono_type_get_type(gpointer type);
extern void mono_field_static_get_value(gpointer vt, gpointer field, void *value);
extern void mono_field_get_value(gpointer obj, gpointer field, void *value);
extern int engine_pthread_main_np(void);
extern guint64 engine_mach_time(void);

static gint atomic_load_i(volatile gint *p) { return g_atomic_int_add(p, 0); }
static gboolean try_spin_lock(volatile gint *p) {
  if (g_atomic_int_add(p, 1) == 0) return TRUE;
  g_atomic_int_add(p, -1);
  return FALSE;
}
static void spin_lock(volatile gint *p) { while (!try_spin_lock(p)) {} }
static void spin_unlock(volatile gint *p) { g_atomic_int_add(p, -1); }

static gboolean str_eq(const char *a, const char *b) {
  return a != NULL && b != NULL && strcmp(a, b) == 0;
}

static gboolean guid_eq(const char *a, const char *b) {
  guint i;
  if (a == NULL || b == NULL) return FALSE;
  for (i = 0; b[i] != '\0'; i++) {
    char ca = a[i], cb = b[i];
    if (ca == '\0') return FALSE;
    if (ca >= 'A' && ca <= 'F') ca += 'a' - 'A';
    if (cb >= 'A' && cb <= 'F') cb += 'a' - 'A';
    if (ca != cb) return FALSE;
  }
  return a[i] == '\0';
}

static gboolean str_contains(const char *haystack, const char *needle) {
  return haystack != NULL && needle != NULL && strstr(haystack, needle) != NULL;
}

static gboolean copy_cstr(char *dst, guint cap, const char *src) {
  guint len;
  if (dst == NULL || src == NULL || cap == 0u) return FALSE;
  len = (guint)strlen(src);
  if (len >= cap) return FALSE;
  memcpy(dst, src, len + 1u);
  return TRUE;
}

static gpointer tracked_root(gpointer obj, guint *op_alloc) {
  gpointer h;
  if (obj == NULL) return NULL;
  h = mono_gchandle_new_v2(obj, FALSE);
  if (h != NULL) {
    (*op_alloc)++;
    g_atomic_int_add(&engine_state.lifetime_handles, 1);
    return h;
  }
  return NULL;
}

static void tracked_unroot(gpointer h, guint *op_freed) {
  if (h != NULL) {
    mono_gchandle_free_v2(h);
    (*op_freed)++;
    g_atomic_int_add(&engine_state.lifetime_freed, 1);
  }
}

static gboolean is_seam_target(gpointer method) {
  gpointer klass, image;
  if (method == NULL || mono_method_get_token(method) != BRIDGE_SEAM_METHOD_TOKEN) return FALSE;
  klass = mono_method_get_class(method);
  if (klass == NULL || mono_class_get_type_token(klass) != BRIDGE_SEAM_TYPE_TOKEN) return FALSE;
  image = mono_class_get_image(klass);
  return image != NULL &&
         str_eq(mono_image_get_name(image), BRIDGE_SEAM_ASSEMBLY) &&
         guid_eq(mono_image_get_guid(image), BRIDGE_SEAM_MVID);
}

static gboolean check_static_root(
    gpointer domain,
    gpointer game_image,
    const RootSpec *spec,
    gboolean require_non_null,
    guint *op_alloc,
    guint *op_freed) {
  gpointer klass, vt, field, ftype, value = NULL, handle = NULL;
  gint tcode;
  klass = mono_class_from_name(game_image, "", spec->name);
  if (klass == NULL || mono_class_get_type_token(klass) != spec->owner_token) return FALSE;
  vt = mono_unity_class_try_get_vtable(domain, klass);
  field = mono_class_get_field(klass, spec->field_token);
  if (vt == NULL || field == NULL || mono_field_get_parent(field) != klass ||
      (mono_field_get_flags(field) & 0x0010u) == 0) return FALSE;
  ftype = mono_field_get_type(field);
  tcode = ftype == NULL ? 0 : mono_type_get_type(ftype);
  if (tcode != 0x12 && tcode != 0x1c) return FALSE;
  mono_field_static_get_value(vt, field, &value);
  if (value == NULL) return !require_non_null;
  handle = tracked_root(value, op_alloc);
  if (handle == NULL) return FALSE;
  tracked_unroot(handle, op_freed);
  return TRUE;
}

static gboolean verify_required_roots(
    gpointer domain,
    const RootSpec *roots,
    guint count,
    guint *failure_out,
    guint *op_alloc,
    guint *op_freed) {
  gpointer game_image;
  guint i;
  if (count == 0) return TRUE;
  game_image = mono_image_loaded(BRIDGE_GAME_ASSEMBLY);
  if (game_image == NULL || !guid_eq(mono_image_get_guid(game_image), BRIDGE_GAME_MVID)) {
    *failure_out = 100u;
    return FALSE;
  }
  for (i = 0; i < count; i++) {
    if (!check_static_root(domain, game_image, &roots[i], TRUE, op_alloc, op_freed)) {
      *failure_out = i + 1u;
      return FALSE;
    }
  }
  return TRUE;
}

static gint compute_optional_roots_mask(
    gpointer domain,
    const RootSpec *opt_roots,
    guint count,
    guint *op_alloc,
    guint *op_freed) {
  gpointer game_image, klass, vt, field, ftype, value;
  gint mask = 0, tcode;
  guint i;
  if (count == 0) return 0;
  game_image = mono_image_loaded(BRIDGE_GAME_ASSEMBLY);
  if (game_image == NULL || !guid_eq(mono_image_get_guid(game_image), BRIDGE_GAME_MVID)) return -1;
  for (i = 0; i < count; i++) {
    klass = mono_class_from_name(game_image, "", opt_roots[i].name);
    if (klass == NULL || mono_class_get_type_token(klass) != opt_roots[i].owner_token) return -1;
    vt = mono_unity_class_try_get_vtable(domain, klass);
    field = mono_class_get_field(klass, opt_roots[i].field_token);
    if (field == NULL || mono_field_get_parent(field) != klass ||
        (mono_field_get_flags(field) & 0x0010u) == 0) return -1;
    ftype = mono_field_get_type(field);
    tcode = ftype == NULL ? 0 : mono_type_get_type(ftype);
    if (tcode != 0x12 && tcode != 0x1c) return -1;
    if (vt != NULL) {
      value = NULL;
      mono_field_static_get_value(vt, field, &value);
      if (value != NULL) {
        gpointer h = tracked_root(value, op_alloc);
        if (h == NULL) return -1;
        tracked_unroot(h, op_freed);
        mask |= (1 << (gint)i);
      }
    }
  }
  return mask;
}

static gboolean ensure_bridge_dispatch(gpointer domain, gboolean allow_load, gint *err_out) {
  gpointer image, assembly, klass, method;
  const char *name, *mvid;
  if (engine_state.dispatch_method != NULL) return TRUE;
  image = mono_image_loaded(BRIDGE_ASSEMBLY_NAME);
  if (image == NULL) {
    if (!allow_load) return FALSE;
    assembly = mono_domain_assembly_open(domain, BRIDGE_ASSEMBLY_PATH);
    if (assembly == NULL) { *err_out = 3; return FALSE; }
    image = mono_assembly_get_image(assembly);
    g_atomic_int_add(&engine_state.lifetime_loads, 1);
  }
  name = image == NULL ? NULL : mono_image_get_name(image);
  mvid = image == NULL ? NULL : mono_image_get_guid(image);
  if (!str_eq(name, BRIDGE_ASSEMBLY_NAME) || !guid_eq(mvid, BRIDGE_ASSEMBLY_MVID)) {
    *err_out = 4;
    return FALSE;
  }
  klass = mono_class_from_name(image, "LabBridge", "Bridge");
  if (klass == NULL || mono_class_get_type_token(klass) != BRIDGE_TYPE_TOKEN) {
    *err_out = 5;
    return FALSE;
  }
  method = mono_class_get_method_from_name(klass, "Dispatch", 8);
  if (method == NULL || mono_method_get_class(method) != klass ||
      mono_method_get_token(method) != BRIDGE_DISPATCH_TOKEN) {
    *err_out = 5;
    return FALSE;
  }
  copy_cstr(engine_state.assembly_name, sizeof(engine_state.assembly_name), name);
  copy_cstr(engine_state.assembly_mvid, sizeof(engine_state.assembly_mvid), mvid);
  engine_state.dispatch_method = method;
  g_atomic_int_add(&engine_state.dispatch_validated, 1);
  return TRUE;
}


static void execute_read_mailbox(void) {
  gpointer domain, ch_s = NULL, id_s = NULL, arg_s = NULL, res_o = NULL, exc = NULL;
  gpointer ch_h = NULL, id_h = NULL, arg_h = NULL, res_h = NULL;
  char *utf8 = NULL;
  guint alloc_cnt = 0, free_cnt = 0, root_fail = 0, limit, len = 0;
  gint err = 0, op = 0, ttl = 0, ver = 0, opt_mask = 0, dom_id = 0;
  guint64 t0 = 0, t1 = 0;
  char local_channel[64], local_req[40], local_args[MAX_ARGS_BYTES];
  RootSpec local_roots[MAX_ROOTS], local_opts[MAX_OPT_ROOTS];
  guint r_cnt, o_cnt;

  if (!try_spin_lock(&read_mailbox.lock)) return;
  if (atomic_load_i(&read_mailbox.pending) != 1) {
    spin_unlock(&read_mailbox.lock);
    return;
  }
  memcpy(local_channel, read_mailbox.channel, sizeof(local_channel));
  memcpy(local_req, read_mailbox.request_id, sizeof(local_req));
  memcpy(local_args, read_mailbox.args_json, sizeof(local_args));
  r_cnt = read_mailbox.root_count;
  o_cnt = read_mailbox.opt_root_count;
  limit = read_mailbox.result_limit;
  if (r_cnt > 0) memcpy(local_roots, read_mailbox.roots, r_cnt * sizeof(RootSpec));
  if (o_cnt > 0) memcpy(local_opts, read_mailbox.opt_roots, o_cnt * sizeof(RootSpec));
  g_atomic_int_add(&read_mailbox.pending, -1);
  spin_unlock(&read_mailbox.lock);

  if (atomic_load_i(&engine_state.in_bridge) != 0) return;
  g_atomic_int_add(&engine_state.in_bridge, 1);

  t0 = engine_mach_time();
  domain = mono_domain_get();
  if (domain == NULL || (engine_state.domain != NULL && engine_state.domain != domain)) {
    err = 2;
    goto finish;
  }
  engine_state.domain = domain;
  if (!verify_required_roots(domain, local_roots, r_cnt, &root_fail, &alloc_cnt, &free_cnt)) {
    err = 13;
    goto finish;
  }
  opt_mask = compute_optional_roots_mask(domain, local_opts, o_cnt, &alloc_cnt, &free_cnt);
  if (opt_mask < 0) {
    err = 13;
    goto finish;
  }
  if (!ensure_bridge_dispatch(domain, TRUE, &err)) goto finish;

  ch_s = mono_string_new(domain, local_channel);
  ch_h = tracked_root(ch_s, &alloc_cnt);
  if (ch_h == NULL) { err = 6; goto finish; }

  id_s = mono_string_new(domain, local_req);
  id_h = tracked_root(id_s, &alloc_cnt);
  if (id_h == NULL) { err = 6; goto finish; }

  arg_s = mono_string_new(domain, local_args);
  arg_h = tracked_root(arg_s, &alloc_cnt);
  if (arg_h == NULL) { err = 6; goto finish; }

  ch_s = mono_gchandle_get_target_v2(ch_h);
  id_s = mono_gchandle_get_target_v2(id_h);
  arg_s = mono_gchandle_get_target_v2(arg_h);
  if (ch_s == NULL || id_s == NULL || arg_s == NULL) { err = 6; goto finish; }

  dom_id = mono_domain_get_id(domain);
  {
    void *params[8] = { ch_s, &op, id_s, arg_s, &ttl, &ver, &opt_mask, &dom_id };
    t0 = engine_mach_time();
    res_o = mono_runtime_invoke(engine_state.dispatch_method, NULL, params, &exc);
    t1 = engine_mach_time();
  }
  g_atomic_int_add(&engine_state.lifetime_reads, 1);
  if (exc != NULL || res_o == NULL) { err = 7; goto finish; }
  res_h = tracked_root(res_o, &alloc_cnt);
  if (res_h == NULL) { err = 6; goto finish; }
  res_o = mono_gchandle_get_target_v2(res_h);
  utf8 = res_o == NULL ? NULL : mono_string_to_utf8(res_o);
  if (limit == 0 || limit > MAX_READ_BYTES) limit = MAX_READ_BYTES;
  len = utf8 == NULL ? 0u : (guint)strlen(utf8);
  if (len == 0u || len >= limit) { err = 8; goto finish; }

finish:
  if (t1 == 0) t1 = engine_mach_time();
  tracked_unroot(res_h, &free_cnt);
  tracked_unroot(arg_h, &free_cnt);
  tracked_unroot(id_h, &free_cnt);
  tracked_unroot(ch_h, &free_cnt);

  spin_lock(&read_mailbox.lock);
  read_mailbox.error_code = err;
  read_mailbox.root_failure = root_fail;
  read_mailbox.handles_allocated = alloc_cnt;
  read_mailbox.handles_freed = free_cnt;
  read_mailbox.os_thread_id = engine_state.selected_thread;
  read_mailbox.started_ticks = t0;
  read_mailbox.finished_ticks = t1;
  if (err == 0 && utf8 != NULL && len > 0u && len < MAX_READ_BYTES) {
    memcpy(read_mailbox.result, utf8, len);
    read_mailbox.result[len] = '\0';
    read_mailbox.result_length = len;
  } else {
    read_mailbox.result[0] = '\0';
    read_mailbox.result_length = 0u;
  }
  read_mailbox.generation += 1u;
  spin_unlock(&read_mailbox.lock);

  if (utf8 != NULL) mono_free(utf8);
  g_atomic_int_add(&engine_state.in_bridge, -1);
}

static void execute_command_mailbox(void) {
  gpointer domain, ch_s = NULL, id_s = NULL, arg_s = NULL, res_o = NULL, exc = NULL;
  gpointer ch_h = NULL, id_h = NULL, arg_h = NULL, res_h = NULL;
  char *utf8 = NULL;
  guint alloc_cnt = 0, free_cnt = 0, root_fail = 0, limit, len = 0;
  gint err = 0, op, ttl, ver, opt_mask = 0, dom_id = 0;
  guint64 reg_ticks, t0 = 0, t1 = 0;
  char local_channel[64], local_req[40], local_args[MAX_ARGS_BYTES];
  RootSpec local_roots[MAX_ROOTS], local_opts[MAX_OPT_ROOTS];
  guint r_cnt, o_cnt;

  if (!try_spin_lock(&command_mailbox.lock)) return;
  if (atomic_load_i(&command_mailbox.pending) != 1) {
    spin_unlock(&command_mailbox.lock);
    return;
  }
  op = command_mailbox.operation;
  ttl = command_mailbox.ttl_ms;
  ver = command_mailbox.expected_version;
  reg_ticks = command_mailbox.registered_ticks;
  r_cnt = command_mailbox.root_count;
  o_cnt = command_mailbox.opt_root_count;
  limit = command_mailbox.result_limit;
  memcpy(local_channel, command_mailbox.channel, sizeof(local_channel));
  memcpy(local_req, command_mailbox.request_id, sizeof(local_req));
  memcpy(local_args, command_mailbox.args_json, sizeof(local_args));
  if (r_cnt > 0) memcpy(local_roots, command_mailbox.roots, r_cnt * sizeof(RootSpec));
  if (o_cnt > 0) memcpy(local_opts, command_mailbox.opt_roots, o_cnt * sizeof(RootSpec));
  g_atomic_int_add(&command_mailbox.pending, -1);
  spin_unlock(&command_mailbox.lock);

  if (op == 1) {
    guint64 elapsed_ms = (engine_mach_time() - reg_ticks) * COMMAND_TIMEBASE_NUMER / COMMAND_TIMEBASE_DENOM / 1000000ULL;
    ttl = elapsed_ms >= (guint64)ttl ? 0 : ttl - (gint)elapsed_ms;
  }

  if (atomic_load_i(&engine_state.in_bridge) != 0) return;
  g_atomic_int_add(&engine_state.in_bridge, 1);

  t0 = engine_mach_time();
  domain = mono_domain_get();
  if (domain == NULL || (engine_state.domain != NULL && engine_state.domain != domain)) {
    err = 2;
    goto finish;
  }
  engine_state.domain = domain;

  if (op == 3) {
    if (!ensure_bridge_dispatch(domain, FALSE, &err)) {
      goto finish;
    }
  } else {
    if (op >= 0 && op <= 2) {
      if (!verify_required_roots(domain, local_roots, r_cnt, &root_fail, &alloc_cnt, &free_cnt)) {
        err = 13;
        goto finish;
      }
      opt_mask = compute_optional_roots_mask(domain, local_opts, o_cnt, &alloc_cnt, &free_cnt);
      if (opt_mask < 0) {
        err = 13;
        goto finish;
      }
    }
    if (!ensure_bridge_dispatch(domain, TRUE, &err)) goto finish;
  }

  ch_s = mono_string_new(domain, local_channel);
  ch_h = tracked_root(ch_s, &alloc_cnt);
  if (ch_h == NULL) { err = 6; goto finish; }

  id_s = mono_string_new(domain, local_req);
  id_h = tracked_root(id_s, &alloc_cnt);
  if (id_h == NULL) { err = 6; goto finish; }

  arg_s = mono_string_new(domain, local_args);
  arg_h = tracked_root(arg_s, &alloc_cnt);
  if (arg_h == NULL) { err = 6; goto finish; }

  ch_s = mono_gchandle_get_target_v2(ch_h);
  id_s = mono_gchandle_get_target_v2(id_h);
  arg_s = mono_gchandle_get_target_v2(arg_h);
  if (ch_s == NULL || id_s == NULL || arg_s == NULL) { err = 6; goto finish; }

  dom_id = mono_domain_get_id(domain);
  {
    void *params[8] = { ch_s, &op, id_s, arg_s, &ttl, &ver, &opt_mask, &dom_id };
    t0 = engine_mach_time();
    res_o = mono_runtime_invoke(engine_state.dispatch_method, NULL, params, &exc);
    t1 = engine_mach_time();
  }
  g_atomic_int_add(&engine_state.lifetime_commands, 1);
  if (exc != NULL || res_o == NULL) { err = 7; goto finish; }
  res_h = tracked_root(res_o, &alloc_cnt);
  if (res_h == NULL) { err = 6; goto finish; }
  res_o = mono_gchandle_get_target_v2(res_h);
  utf8 = res_o == NULL ? NULL : mono_string_to_utf8(res_o);
  if (limit == 0 || limit > MAX_CMD_BYTES) limit = MAX_CMD_BYTES;
  len = utf8 == NULL ? 0u : (guint)strlen(utf8);
  if (len == 0u || len >= limit) { err = 8; goto finish; }

finish:
  if (t1 == 0) t1 = engine_mach_time();
  tracked_unroot(res_h, &free_cnt);
  tracked_unroot(arg_h, &free_cnt);
  tracked_unroot(id_h, &free_cnt);
  tracked_unroot(ch_h, &free_cnt);

  spin_lock(&command_mailbox.lock);
  command_mailbox.error_code = err;
  command_mailbox.root_failure = root_fail;
  command_mailbox.handles_allocated = alloc_cnt;
  command_mailbox.handles_freed = free_cnt;
  command_mailbox.os_thread_id = engine_state.selected_thread;
  command_mailbox.started_ticks = t0;
  command_mailbox.finished_ticks = t1;
  if (err == 0 && utf8 != NULL && len > 0u && len < MAX_CMD_BYTES) {
    memcpy(command_mailbox.result, utf8, len);
    command_mailbox.result[len] = '\0';
    command_mailbox.result_length = len;
  } else {
    command_mailbox.result[0] = '\0';
    command_mailbox.result_length = 0u;
  }
  command_mailbox.generation += 1u;
  spin_unlock(&command_mailbox.lock);

  if (utf8 != NULL) mono_free(utf8);
  g_atomic_int_add(&engine_state.in_bridge, -1);
}

void on_enter(GumInvocationContext *context) {
  InvocationSlot *slot = GUM_IC_GET_INVOCATION_DATA(context, InvocationSlot);
  guint bad_scope;
  gint r_pend, c_pend, stopped;
  slot->tracked = slot->selected = slot->cleanup_only = 0;

  stopped = atomic_load_i(&engine_state.stopped);
  r_pend = atomic_load_i(&read_mailbox.pending);
  c_pend = atomic_load_i(&command_mailbox.pending);
  if (stopped == 0 && r_pend != 1 && c_pend != 1) return;

  g_atomic_int_add(&engine_state.active, 1);
  if (stopped != 0) {
    if (c_pend != 1 || command_mailbox.operation != 3 ||
        !is_seam_target(gum_invocation_context_get_nth_argument(context, 0))) {
      g_atomic_int_add(&engine_state.active, -1);
      return;
    }
    slot->tracked = 1;
    slot->cleanup_only = 1;
    g_atomic_int_add(&engine_state.inflight, 1);
    goto verify_seam;
  }

  if (atomic_load_i(&engine_state.in_bridge) != 0 ||
      !is_seam_target(gum_invocation_context_get_nth_argument(context, 0))) {
    g_atomic_int_add(&engine_state.active, -1);
    return;
  }

  if (c_pend == 1 && g_atomic_int_add(&command_mailbox.raw_seen, 1) >= RAW_BUDGET_PER_OP) {
    spin_lock(&command_mailbox.lock);
    if (atomic_load_i(&command_mailbox.pending) == 1) {
      g_atomic_int_add(&command_mailbox.pending, -1);
      command_mailbox.error_code = 9;
      command_mailbox.generation += 1u;
    }
    spin_unlock(&command_mailbox.lock);
    g_atomic_int_add(&engine_state.active, -1);
    return;
  }
  if (r_pend == 1 && c_pend == 0 && g_atomic_int_add(&read_mailbox.raw_seen, 1) >= RAW_BUDGET_PER_OP) {
    spin_lock(&read_mailbox.lock);
    if (atomic_load_i(&read_mailbox.pending) == 1) {
      g_atomic_int_add(&read_mailbox.pending, -1);
      read_mailbox.error_code = 9;
      read_mailbox.generation += 1u;
    }
    spin_unlock(&read_mailbox.lock);
    g_atomic_int_add(&engine_state.active, -1);
    return;
  }

  slot->tracked = 1;
  g_atomic_int_add(&engine_state.inflight, 1);

verify_seam:
  bad_scope = (engine_pthread_main_np() != 1 ? 1u : 0u) |
              (gum_invocation_context_get_nth_argument(context, 1) != NULL ? 2u : 0u) |
              (gum_invocation_context_get_nth_argument(context, 3) == NULL ? 4u : 0u) |
              (atomic_load_i(&engine_state.selected) != 0 ? 8u : 0u);
  if (bad_scope != 0) {
    engine_state.seam_failure = bad_scope;
    g_atomic_int_add(&engine_state.inflight, -1);
    slot->tracked = 0;
    g_atomic_int_add(&engine_state.active, -1);
    return;
  }

  engine_state.outer_method = gum_invocation_context_get_nth_argument(context, 0);
  engine_state.outer_object = gum_invocation_context_get_nth_argument(context, 1);
  engine_state.outer_exception = gum_invocation_context_get_nth_argument(context, 3);
  engine_state.selected_thread = gum_invocation_context_get_thread_id(context);
  g_atomic_int_add(&engine_state.outer_matches, 1);
  g_atomic_int_add(&engine_state.selected, 1);
  slot->selected = 1;
  g_atomic_int_add(&engine_state.active, -1);
}

void on_leave(GumInvocationContext *context) {
  InvocationSlot *slot = GUM_IC_GET_INVOCATION_DATA(context, InvocationSlot);
  if (!slot->tracked) return;
  g_atomic_int_add(&engine_state.active, 1);
  if (slot->selected) {
    engine_state.outer_method = NULL;
    engine_state.outer_object = NULL;
    engine_state.outer_exception = NULL;
    engine_state.inner_error = NULL;
    g_atomic_int_add(&engine_state.selected, -1);
    slot->selected = 0;
  }
  g_atomic_int_add(&engine_state.outer_leaves, 1);
  g_atomic_int_add(&engine_state.inflight, -1);
  slot->tracked = 0;
  g_atomic_int_add(&engine_state.active, -1);
}

void on_inner_enter(GumInvocationContext *context) {
  InvocationSlot *slot = GUM_IC_GET_INVOCATION_DATA(context, InvocationSlot);
  slot->tracked = 0;
  if (atomic_load_i(&engine_state.selected) != 1 || atomic_load_i(&engine_state.in_bridge) != 0) return;
  g_atomic_int_add(&engine_state.active, 1);
  if (engine_pthread_main_np() == 1 &&
      gum_invocation_context_get_thread_id(context) == engine_state.selected_thread &&
      gum_invocation_context_get_nth_argument(context, 0) == engine_state.outer_method &&
      gum_invocation_context_get_nth_argument(context, 1) == engine_state.outer_object &&
      gum_invocation_context_get_nth_argument(context, 3) == engine_state.outer_exception &&
      gum_invocation_context_get_nth_argument(context, 4) != NULL) {
    slot->tracked = 1;
    engine_state.inner_error = gum_invocation_context_get_nth_argument(context, 4);
    g_atomic_int_add(&engine_state.inflight, 1);
    g_atomic_int_add(&engine_state.inner_matches, 1);
    /* Run close/cancel BEFORE ExecuteTasks drains posted delegates! */
    if (atomic_load_i(&command_mailbox.pending) == 1 && command_mailbox.operation == 3) {
      execute_command_mailbox();
    }
  }
  g_atomic_int_add(&engine_state.active, -1);
}

void on_inner_leave(GumInvocationContext *context) {
  InvocationSlot *slot = GUM_IC_GET_INVOCATION_DATA(context, InvocationSlot);
  if (!slot->tracked) return;
  g_atomic_int_add(&engine_state.active, 1);
  if (engine_state.outer_exception != NULL && *engine_state.outer_exception == NULL &&
      engine_state.inner_error != NULL && mono_error_ok(engine_state.inner_error)) {
    /* Single-arbiter rule: at most ONE mailbox executes per leave; command preempts read! */
    if (atomic_load_i(&command_mailbox.pending) == 1 && command_mailbox.operation != 3) {
      execute_command_mailbox();
    } else if (atomic_load_i(&read_mailbox.pending) == 1 && atomic_load_i(&engine_state.stopped) == 0) {
      execute_read_mailbox();
    }
  }
  g_atomic_int_add(&engine_state.inner_leaves, 1);
  g_atomic_int_add(&engine_state.inflight, -1);
  slot->tracked = 0;
  g_atomic_int_add(&engine_state.active, -1);
}

guint engine_state_bytes(void) { return (guint)sizeof(EngineRuntimeState); }
guint read_mailbox_bytes(void) { return (guint)sizeof(ReadMailbox); }
guint command_mailbox_bytes(void) { return (guint)sizeof(CommandMailbox); }

void engine_init(void) {
  memset(&engine_state, 0, sizeof(EngineRuntimeState));
  memset(&read_mailbox, 0, sizeof(ReadMailbox));
  memset(&command_mailbox, 0, sizeof(CommandMailbox));
}

void engine_stop(void) {
  g_atomic_int_add(&engine_state.stopped, 1);
}

const char *engine_assembly_identity(guint field) {
  if (atomic_load_i(&engine_state.dispatch_validated) != 1) return NULL;
  if (field == 0u) return engine_state.assembly_name;
  if (field == 1u) return engine_state.assembly_mvid;
  return NULL;
}

guint engine_stat(guint idx) {
  switch (idx) {
    case 0: return (guint)atomic_load_i(&engine_state.active);
    case 1: return (guint)atomic_load_i(&engine_state.inflight);
    case 2: return (guint)atomic_load_i(&engine_state.in_bridge);
    case 3: return (guint)atomic_load_i(&engine_state.stopped);
    case 4: return (guint)atomic_load_i(&engine_state.selected);
    case 5: return (guint)atomic_load_i(&engine_state.outer_matches);
    case 6: return (guint)atomic_load_i(&engine_state.inner_matches);
    case 7: return (guint)atomic_load_i(&engine_state.outer_leaves);
    case 8: return (guint)atomic_load_i(&engine_state.inner_leaves);
    case 9: return (guint)atomic_load_i(&engine_state.lifetime_loads);
    case 10: return (guint)atomic_load_i(&engine_state.lifetime_reads);
    case 11: return (guint)atomic_load_i(&engine_state.lifetime_commands);
    case 12: return 0u;
    case 13: return (guint)atomic_load_i(&engine_state.lifetime_handles);
    case 14: return (guint)atomic_load_i(&engine_state.lifetime_freed);
    case 15: return engine_state.seam_failure;
    case 16: return (guint)atomic_load_i(&engine_state.dispatch_validated);
    default: return 0u;
  }
}

int submit_read_op(
    const char *channel,
    const char *request_id,
    const char *args_json,
    guint result_limit,
    const RootSpec *roots,
    guint root_count,
    const RootSpec *opt_roots,
    guint opt_root_count,
    guint *expected_gen_out) {
  if (atomic_load_i(&engine_state.stopped) != 0) return 0;
  if (root_count > MAX_ROOTS || opt_root_count > MAX_OPT_ROOTS) return 0;
  if (!try_spin_lock(&read_mailbox.lock)) return 0;
  if (atomic_load_i(&read_mailbox.pending) != 0) {
    spin_unlock(&read_mailbox.lock);
    return 0;
  }
  if (!copy_cstr(read_mailbox.channel, sizeof(read_mailbox.channel), channel) ||
      !copy_cstr(read_mailbox.request_id, sizeof(read_mailbox.request_id), request_id) ||
      !copy_cstr(read_mailbox.args_json, sizeof(read_mailbox.args_json), args_json)) {
    spin_unlock(&read_mailbox.lock);
    return 0;
  }
  read_mailbox.result_limit = result_limit;
  read_mailbox.root_count = root_count;
  read_mailbox.opt_root_count = opt_root_count;
  if (root_count > 0) memcpy(read_mailbox.roots, roots, root_count * sizeof(RootSpec));
  if (opt_root_count > 0) memcpy(read_mailbox.opt_roots, opt_roots, opt_root_count * sizeof(RootSpec));
  read_mailbox.raw_seen = 0;
  read_mailbox.error_code = 0;
  read_mailbox.root_failure = 0u;
  read_mailbox.result_length = 0u;
  read_mailbox.result[0] = '\0';
  *expected_gen_out = read_mailbox.generation + 1u;
  g_atomic_int_add(&read_mailbox.pending, 1);
  spin_unlock(&read_mailbox.lock);
  return 1;
}

int poll_read_op(
    guint expected_gen,
    char *out_buf,
    guint capacity,
    guint *out_len,
    gint *out_err,
    guint *out_meta,
    guint64 *out_ticks) {
  int ready = 0;
  if (!try_spin_lock(&read_mailbox.lock)) return 0;
  if (read_mailbox.generation >= expected_gen && atomic_load_i(&read_mailbox.pending) == 0) {
    ready = 1;
    *out_err = read_mailbox.error_code;
    out_meta[0] = read_mailbox.generation;
    out_meta[1] = read_mailbox.root_failure;
    out_meta[2] = read_mailbox.handles_allocated;
    out_meta[3] = read_mailbox.handles_freed;
    out_meta[4] = read_mailbox.os_thread_id;
    out_meta[5] = (guint)atomic_load_i(&read_mailbox.raw_seen);
    out_ticks[0] = read_mailbox.started_ticks;
    out_ticks[1] = read_mailbox.finished_ticks;
    if (read_mailbox.result_length > 0u && read_mailbox.result_length < capacity) {
      memcpy(out_buf, read_mailbox.result, read_mailbox.result_length);
      *out_len = read_mailbox.result_length;
    } else {
      *out_len = 0u;
    }
  }
  spin_unlock(&read_mailbox.lock);
  return ready;
}

int submit_command_op(
    const char *channel,
    gint operation,
    const char *request_id,
    const char *args_json,
    gint ttl_ms,
    gint expected_version,
    guint result_limit,
    const RootSpec *roots,
    guint root_count,
    const RootSpec *opt_roots,
    guint opt_root_count,
    guint *expected_gen_out) {
  if (operation < 0 || operation > 4) return 0;
  if (operation != 3 && atomic_load_i(&engine_state.stopped) != 0) return 0;
  if (root_count > MAX_ROOTS || opt_root_count > MAX_OPT_ROOTS) return 0;
  if (!try_spin_lock(&command_mailbox.lock)) return 0;
  /* Allow op=3 close to supersede an unexecuted pending command on the same channel! */
  if (operation == 3 && atomic_load_i(&command_mailbox.pending) == 1 &&
      str_eq(command_mailbox.channel, channel) && str_eq(command_mailbox.request_id, request_id)) {
    g_atomic_int_add(&command_mailbox.pending, -1);
  }
  if (atomic_load_i(&command_mailbox.pending) != 0) {
    spin_unlock(&command_mailbox.lock);
    return 0;
  }
  if (!copy_cstr(command_mailbox.channel, sizeof(command_mailbox.channel), channel) ||
      !copy_cstr(command_mailbox.request_id, sizeof(command_mailbox.request_id), request_id) ||
      !copy_cstr(command_mailbox.args_json, sizeof(command_mailbox.args_json), args_json)) {
    spin_unlock(&command_mailbox.lock);
    return 0;
  }
  command_mailbox.operation = operation;
  command_mailbox.ttl_ms = ttl_ms;
  command_mailbox.expected_version = expected_version;
  command_mailbox.result_limit = result_limit;
  command_mailbox.root_count = root_count;
  command_mailbox.opt_root_count = opt_root_count;
  command_mailbox.registered_ticks = engine_mach_time();
  if (root_count > 0) memcpy(command_mailbox.roots, roots, root_count * sizeof(RootSpec));
  if (opt_root_count > 0) memcpy(command_mailbox.opt_roots, opt_roots, opt_root_count * sizeof(RootSpec));
  command_mailbox.raw_seen = 0;
  command_mailbox.error_code = 0;
  command_mailbox.root_failure = 0u;
  command_mailbox.result_length = 0u;
  command_mailbox.result[0] = '\0';
  *expected_gen_out = command_mailbox.generation + 1u;
  g_atomic_int_add(&command_mailbox.pending, 1);
  spin_unlock(&command_mailbox.lock);
  return 1;
}

int poll_command_op(
    guint expected_gen,
    char *out_buf,
    guint capacity,
    guint *out_len,
    gint *out_err,
    guint *out_meta,
    guint64 *out_ticks) {
  int ready = 0;
  if (!try_spin_lock(&command_mailbox.lock)) return 0;
  if (command_mailbox.generation >= expected_gen && atomic_load_i(&command_mailbox.pending) == 0) {
    ready = 1;
    *out_err = command_mailbox.error_code;
    out_meta[0] = command_mailbox.generation;
    out_meta[1] = command_mailbox.root_failure;
    out_meta[2] = command_mailbox.handles_allocated;
    out_meta[3] = command_mailbox.handles_freed;
    out_meta[4] = command_mailbox.os_thread_id;
    out_meta[5] = (guint)atomic_load_i(&command_mailbox.raw_seen);
    out_ticks[0] = command_mailbox.started_ticks;
    out_ticks[1] = command_mailbox.finished_ticks;
    if (command_mailbox.result_length > 0u && command_mailbox.result_length < capacity) {
      memcpy(out_buf, command_mailbox.result, command_mailbox.result_length);
      *out_len = command_mailbox.result_length;
    } else {
      *out_len = 0u;
    }
  }
  spin_unlock(&command_mailbox.lock);
  return ready;
}
