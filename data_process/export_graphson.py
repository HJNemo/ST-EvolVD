import pandas as pd
import os
import subprocess
import shutil
import re
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

MAX_WORKERS = os.cpu_count() - 1 if os.cpu_count() > 4 else 1

JOERN_PARSE_CMD = "joern-parse"
JOERN_EXPORT_CMD = "joern-export"


FAST_JVM_ENV = os.environ.copy()
FAST_JVM_ENV['JAVA_OPTS'] = '-XX:+TieredCompilation -XX:TieredStopAtLevel=1 -Xverify:none -Xms64m -Xmx512m'

if os.path.exists("/dev/shm"):
    TEMP_SPACE_BASE = Path("/dev/shm/joern_temp_workspace")
else:
    TEMP_SPACE_BASE = Path("..") / "temp" / "working_space"

COMMON_MOCKS = """
#define UNUSED_ATTR
#define UNUSED
#define G_GNUC_UNUSED
#define GCC_FMT_ATTR(...)
#define STATUS_PARAM
#define av_restrict
#define av_cold
#define coroutine_fn
#define av_always_inline
#define always_inline
#define attribute_align_arg
#define av_noinline
#define OPPROTO
#define QEMU_NORETURN
#define av_flatten
#define QEMU_WARN_UNUSED_RESULT
#define CUDAAPI
#define WINAPI
#define CALLBACK
#define av_unused
#define static_inline
#define INLINE inline
#define __inline inline
#define __inline__ inline
#define __forceinline inline
#define __init
#define __exit
#define __user
#define __kernel
#define asmlinkage
#define visible
#define __attribute__(x)
#define __extension__
#define ATTRIBUTE_GROUPS(...)
#define av_noreturn
#define QEMU_BUILD_BUG_ON(...) 

#define explicit
#define virtual
#define override
#define final
#define ZEND_API
#define __sched
#define notrace
#define __weak
#define ZEND_FASTCALL
#define fastcall
#define __meminit
#define NOINLINE
#define GC_CALL
#define NO_INLINE
#define CMSEXPORT
#define MagickPrivate
#define SQLITE_NOINLINE
#define PHPAPI
#define __init_refok
#define MagickExport
#define VCAPITYPE
#define __devexit
#define ZEXPORT
#define FAST_FUNC
#define __latent_entropy
#define __visible
#define __iomem
#define QDECL
#define __exception
#define BROTLI_NOINLINE
#define __kprobes
#define dotraplinkage
#define zend_always_inline
#define ICE_noinline
#define __noreturn
#define __maybe_unused
#define __ref
#define __must_check

/* ======================== Wrappers/Function Macros ======================== */
#define container_of(ptr, type, member) ((type *)(ptr))
#define offsetof(TYPE, MEMBER) ((size_t) &((TYPE *)0)->MEMBER)
#define likely(x) (x)
#define unlikely(x) (x)
#define BUG_ON(x)
#define WARN_ON(x)

#define BGD_DECLARE(type) type
#define PHP_FUNCTION(name) void name()
#define ZEND_NUM_ARGS() 0
#define TSRMLS_CC
#define TSRMLS_DC

#define PHP_METHOD(classname, name) void name()
#define MYSQLND_METHOD(classname, name) void name()
#define DEFUN(name, ...) void name()
#define STACK_OF(type) int
#define SPL_METHOD(classname, name) void name()
#define DEFINE_TRACE(name) void name()
#define C(x) x
#define DEFINE_TRACE_WRAPPERS(x) void x()
#define DEFINE_INLINE_VIRTUAL_TRACE(x) void x()

#define FUNCC(name) name
#define glue(a, b) a##b
#define PARAM(n) (0)
#define RETURN() return

/* ======================== Typedef Mocks ======================== */
typedef int bool; typedef int int8_t; typedef int int16_t; typedef int int32_t;
typedef int int64_t; typedef int uint8_t; typedef int uint16_t; typedef int uint32_t;
typedef int uint64_t; typedef int u8; typedef int u16; typedef int u32; typedef int u64;
typedef int size_t; typedef int ssize_t; typedef void* LPVOID; typedef int DWORD;

typedef int OMX_ERRORTYPE;
typedef int MagickBooleanType;
typedef int zval;
typedef int status_t;
typedef int ut64;
typedef int CMS_ContentInfo;
typedef int omx_vdec;
typedef int omx_video;
typedef int omx_venc;
typedef int Sdb;
typedef int sock;
typedef int Handle;
typedef int Object;
typedef int String;
typedef int GC_API;
typedef int TEE_Result;
typedef int sk_buff;
typedef int MagickOffsetType;
typedef int JSObject;
typedef int ip_tunnel;
typedef int ContainerNode;
typedef int Vector;
typedef int jobject;
typedef int php_stream;
typedef int Bucket;
typedef int HttpNetworkSession;
typedef int CameraSource;
typedef int PeopleHandler;
typedef int reloc_t;
typedef int SSL_CIPHER;
typedef int RBinReloc;
typedef int TriState;
typedef int OMX;
typedef int page;
typedef int GURL;
typedef int JsVar;
typedef int addr_t;
typedef int LayoutRect;
typedef int Resource;
typedef int SuggestionState;
typedef int HTMLElement;
typedef int tSDP_DISC_REC;
typedef int IndexedDBDatabase;
typedef int NavigationPolicy;

typedef int ovs_be16; typedef int ovs_be32; typedef int ovs_be64;
typedef int float32; typedef int float64; typedef int float16;
typedef int vm_area_struct; typedef int target_phys_addr_t;
typedef int gboolean; typedef int AVFrame; typedef int OMXContext;

typedef char* va_list;
#define va_start(ap, last)
#define va_end(ap)
#define va_arg(ap, type) (0)
#define stderr ((void*)0)
#define stdout ((void*)0)
#define FILE int
"""

def is_cpp_code(code: str) -> bool:
    cpp_indicators = [
        '::', 'std::', 'template <', 'template<',
        'public:', 'private:', 'protected:',
        'catch (', 'catch(', 'throw ', 'virtual ', 'constexpr ',
        'reinterpret_cast', 'static_cast', 'dynamic_cast', 'const_cast',
        'std::vector', 'std::string', 'std::unique_ptr', 'std::shared_ptr',
        'scoped_refptr', 'FromMojom'
    ]
    for ind in cpp_indicators:
        if ind in code:
            return True
    if re.search(r'\bnew\s+[A-Z_]', code) or re.search(r'\bdelete\s+[A-Za-z_]', code):
        return True
    return False


KNOWN_TYPES = set([
    'void', 'int', 'char', 'short', 'long', 'float', 'double',
    'struct', 'union', 'enum', 'bool', '_Bool', 'auto', 'size_t', 'ssize_t'
])


def preprocess_code(original_code: str) -> str:
    if not isinstance(original_code, str):
        return ""

    fixed_code = original_code.replace("##", "_")

    implicit_funcs = [
        "store_versioninfo_gnu_verneed", "component_deinit", "empty_this_buffer",
        "set_parameter", "futex_wake_op", "ikev1_n_print", "OnEmptyBufferDone",
        "ikev2_p_print", "store_versioninfo_gnu_verdef", "pdf_repair_obj_stm",
        "RegisterNonNetworkSubresourceURLLoaderFactories", "allocate_output_buffer",
        "RenderType", "ikev2_vid_print", "get_config", "ikev2_t_print",
        "use_output_buffer", "ikev2_sa_print", "flatten_binder", "netscreen_seek_read",
        "ppp_hdlc_if_print", "parse_cmdline", "OnEvent", "ikev2_n_print",
        "ikev1_cr_print", "WritePixelCacheIndexes", "empty_this_buffer_proxy",
        "ReadPixelCachePixels", "rpl_dio_print", "OnFillBufferDone", "fill_this_buffer",
        "free_buffer", "ikev1_nonce_print", "ShiftImpl", "SiteInstanceTest",
        "ikev1_cert_print", "ikev1_t_print", "ikev2_ke_print", "print_vendor_attr",
        "ikev2_auth_print", "TabManagerTest", "MockAudioRendererHost", "get_parameter",
        "SystemTrayDelegate", "ikev1_id_print", "CMS_sign", "rsvp_obj_print",
        "pdf_load_xobject", "pdf_process_annot", "ReadPixelCacheRegion",
        "WritePixelCacheRegion", "pdf_run_xobject", "mobility_print"
    ]

    def insert_void_if_missing(match):
        prefix = match.group(1)
        func_name = match.group(2)
        paren = match.group(3)
        tokens = re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', prefix)
        has_type = any(token in KNOWN_TYPES for token in tokens)
        if '*' in prefix or '&' in prefix or has_type:
            return match.group(0)
        return f"{prefix}void {func_name}{paren}"

    for func in implicit_funcs:
        pattern = rf'(?m)^([^\n]*?)\b({func})(\s*\()'
        fixed_code = re.sub(pattern, insert_void_if_missing, fixed_code)

    final_code = COMMON_MOCKS + "\n#define _GNU_SOURCE\n" + fixed_code
    return final_code

def run_command(command: str):
    try:
        subprocess.run(
            command, shell=True, check=True, env=FAST_JVM_ENV,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, encoding='utf-8'
        )
    except:
        raise RuntimeError(f"CMD Failed")


def generate_single_version(code_content, version_name, temp_work_base, final_row_dir):
    target_export_dir = final_row_dir / version_name
    if target_export_dir.exists():
        if list(target_export_dir.glob("*.json")): return "Skipped"
        shutil.rmtree(target_export_dir)

    current_temp_work = temp_work_base / version_name
    current_temp_work.mkdir(parents=True, exist_ok=True)
    try:
        processed_code = preprocess_code(code_content)
        file_ext = ".cpp" if is_cpp_code(processed_code) else ".c"
        temp_code_file = current_temp_work / f"source.{file_ext}"
        temp_cpg_bin = current_temp_work / "cpg.bin"
        temp_code_file.write_text(processed_code, encoding='utf-8')
        run_command(f'{JOERN_PARSE_CMD} "{temp_code_file}" -o "{temp_cpg_bin}"')
        run_command(f'{JOERN_EXPORT_CMD} "{temp_cpg_bin}" --repr=all --format=graphson --out "{target_export_dir}"')
        return f"Success(.c)"
    except:
        return "Failed"
    finally:
        if current_temp_work.exists(): shutil.rmtree(current_temp_work)


def process_single_row(task_info: dict):
    row_id = str(task_info['id'])
    filename = task_info['filename']
    cols = ['func'] + [f'ver{i}' for i in range(1, 11)]
    versions = {c: task_info.get(c) for c in cols if task_info.get(c) and isinstance(task_info.get(c), str)}

    final_row_dir = Path("..") / "temp" / "exported_graphson" / filename / row_id
    final_row_dir.mkdir(parents=True, exist_ok=True)
    temp_work_base = TEMP_SPACE_BASE / filename / row_id

    results = []
    try:
        for v_name, code in versions.items():
            res = generate_single_version(code, v_name, temp_work_base, final_row_dir)
            results.append(f"{v_name}:{res}")
        return f"ID {row_id}: {', '.join(results)}"
    finally:
        if temp_work_base.exists(): shutil.rmtree(temp_work_base)


def main(DATA_DIR, FILENAMES_TO_PROCESS):
    for filename in FILENAMES_TO_PROCESS:
        input_csv = DATA_DIR / f"{filename}.csv"
        if not input_csv.exists(): continue
        df = pd.read_csv(input_csv, encoding='utf-8-sig')
        tasks = []
        for _, row in df.iterrows():
            d = row.to_dict()
            d['filename'] = filename
            tasks.append(d)

        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(process_single_row, t) for t in tasks]
            for _ in tqdm(as_completed(futures), total=len(tasks), desc=f"Processing {filename}"):
                pass


if __name__ == "__main__":
    d = Path(f"your path")
    f = [f"file name"]
    main(d, f)

