//! Compiles SQLite, the only C code in here, and makes a list of the languages in `lang/`.
fn main() {
    println!("cargo:rerun-if-changed=sqlite");
    println!("cargo:rerun-if-changed=../lang");
    // src/lang.rs takes this list in: every file there is a language, so that nothing else has to change for a new one
    let mut l: Vec<_> = std::fs::read_dir("../lang").unwrap().map(|e| std::fs::canonicalize(e.unwrap().path()).unwrap()).filter(|p| p.extension().is_some_and(|x| x == "txt")).collect();
    l.sort();
    let l: String = l.iter().map(|p| format!("({:?}, include_str!({:?})), ", p.file_stem().unwrap(), p)).collect();
    std::fs::write(std::path::Path::new(&std::env::var_os("OUT_DIR").unwrap()).join("lang.rs"), format!("const FILES: &[(&str, &str)] = &[{l}];\n")).unwrap();
    // libSQL (host AI memory) links its own SQLite copy into the same binary.
    // If the guest copy keeps the plain sqlite3_* names, every symbol
    // duplicates libSQL's, the linker keeps only one copy (libSQL's), and
    // guest database opens silently bind to the host OS VFS: a path like
    // /data/user/0/<pkg>/databases/x.db is then looked for on the host disk
    // and fails with SQLITE_CANTOPEN. Rename every sqlite3_* identifier in
    // the guest amalgamation to guest_sqlite3_* so both copies link and
    // guest calls (src/natives/sqlite.rs, via link_name) reach the guest
    // VFS. A generated force-include header avoids hundreds of -D flags,
    // which would overflow the MSVC command line. sqlite3_mutex_* is left
    // alone: with SQLITE_THREADSAFE=0 those are macros inside sqlite3.c,
    // not linker symbols.
    let src = std::fs::read_to_string("sqlite/sqlite3.c").unwrap();
    let mut names = std::collections::BTreeSet::new();
    for (i, _) in src.match_indices("sqlite3_") {
        let rest = &src[i..];
        let n = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(rest.len());
        let name = &rest[..n];
        if name.len() > "sqlite3_".len() && !name.starts_with("sqlite3_mutex_") { names.insert(name.to_string()); }
    }
    let header: String = names.iter().map(|n| format!("#define {n} guest_{n}\n")).collect();
    let rename = std::path::Path::new(&std::env::var_os("OUT_DIR").unwrap()).join("guest_sqlite_rename.h");
    std::fs::write(&rename, header).unwrap();
    let mut b = cc::Build::new();
    b.file("sqlite/sqlite3.c").warnings(false);
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") { b.flag(&format!("/FI{}", rename.display())); } else { b.flag("-include").flag(rename.as_os_str()); }
    for (k, v) in [
        ("SQLITE_OS_OTHER", "1"), ("SQLITE_THREADSAFE", "0"), ("SQLITE_TEMP_STORE", "3"), ("SQLITE_OMIT_LOAD_EXTENSION", "1"), ("SQLITE_DEFAULT_MEMSTATUS", "0"),
        ("SQLITE_MAX_MMAP_SIZE", "0"), ("SQLITE_DEFAULT_CACHE_SIZE", "-256"), ("SQLITE_DEFAULT_LOOKASIDE", "128,40"), ("SQLITE_ENABLE_FTS3", "1"), ("SQLITE_ENABLE_FTS3_BACKWARDS", "1"), ("SQLITE_ENABLE_FTS4", "1"),
        ("SQLITE_LIKE_DOESNT_MATCH_BLOBS", "1"), ("SQLITE_OMIT_DEPRECATED", "1"), ("SQLITE_OMIT_TRACE", "1"), ("SQLITE_DEFAULT_FOREIGN_KEYS", "0"),
        ("SQLITE_OMIT_SHARED_CACHE", "1"), ("SQLITE_OMIT_JSON", "1"), ("SQLITE_OMIT_COMPILEOPTION_DIAGS", "1"), ("HAVE_LOCALTIME_R", "0"), ("SQLITE_DEFAULT_JOURNAL_SIZE_LIMIT", "1048576"), ("SQLITE_MAX_EXPR_DEPTH", "1000"),
        // as on Android: renaming a table leaves what others say about it alone
        ("SQLITE_DEFAULT_LEGACY_ALTER_TABLE", "1"), ("SQLITE_MAX_PAGE_COUNT", "1073741823"),
    ] { b.define(k, v); }
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") { b.compiler("clang").include("sqlite/include").flag("-nostdlibinc").flag("-fno-builtin-printf").opt_level_str("z"); } else { b.opt_level(2); }
    b.compile("guest_sqlite3");
}
