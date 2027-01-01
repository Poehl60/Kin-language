mod builtin_sigs;
mod eval;
mod lexer;
mod parser;

use eval::{Eval, Val, json_v_to_val};
use parser::{FnDef, Program};
use std::collections::HashMap;

pub(crate) fn parse_src(path: &str) -> Result<Program, String> {
    let src = std::fs::read_to_string(path)
        .map_err(|e| format!("read: {}", e))?;
    let toks = lexer::Lexer::new(&src).tokenize()
        .map_err(|e| format!("lex: {} at byte {}", e.0, e.1))?;
    let mut p = parser::Parser::new(toks);
    p.parse_program()
        .map_err(|e| format!("parse: {} at tok {}", e.0, e.1))
}

// python kin_lang.load_program: `use "path";` directives
// before any code import fn libraries -- resolved
// file-dir-relative then cwd-relative, merged FLAT,
// collisions + circularity Refuse. imported top-level
// stmts do NOT execute.
pub(crate) fn load_program(path: &str,
                stack: &mut Vec<String>)
        -> Result<(Vec<FnDef>, Vec<parser::Stmt>), String> {
    let prog = parse_src(path)?;
    let abs = std::fs::canonicalize(path)
        .unwrap_or_else(|_| std::path::PathBuf::from(path))
        .to_string_lossy().to_string();
    stack.push(abs);
    let mut fns: Vec<FnDef> = Vec::new();
    let base = std::path::Path::new(path).parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    for u in &prog.uses {
        let c1 = base.join(u);
        let tgt = if c1.is_file() { c1 }
                  else { std::path::PathBuf::from(u) };
        let atgt = std::fs::canonicalize(&tgt)
            .unwrap_or_else(|_| tgt.clone())
            .to_string_lossy().to_string();
        if stack.iter().any(|s| *s == atgt) {
            return Err(format!("use: circular import {}", u));
        }
        if !tgt.is_file() {
            return Err(format!("use: not found {}", u));
        }
        // python passes _stack + [self] by value -- each
        // child sees ancestors+self only, never siblings
        let mut cstack = stack.clone();
        let (sub_fns, _sub_top) = load_program(
            &tgt.to_string_lossy(), &mut cstack)?;
        for f in sub_fns {
            if fns.iter().any(|g| g.name == f.name) {
                return Err(format!(
                    "use: name collision {}", f.name));
            }
            fns.push(f);
        }
    }
    // python quirk: `have` snapshots imported names only --
    // local-local duplicates are allowed (Eval dict: last wins)
    let imported: std::collections::HashSet<String> =
        fns.iter().map(|g| g.name.clone()).collect();
    for f in prog.fns {
        if imported.contains(&f.name) {
            return Err(format!("name collision: {}", f.name));
        }
        fns.push(f);
    }
    Ok((fns, prog.top))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "abi" {
        // organ ABI: kernel(stdin_text) -> JSON [python parity]
        if args.len() < 3 {
            eprintln!("usage: kin_native abi <file.kin>");
            std::process::exit(2);
        }
        let path = &args[2];
        if !std::path::Path::new(path).is_file() {
            println!("{{\"error\": \"read: not found\"}}");
            std::process::exit(1);
        }
        let mut input = String::new();
        use std::io::Read;
        let _ = std::io::stdin().read_to_string(&mut input);
        let mut stack = Vec::new();
        let (fns, top) = match load_program(path, &mut stack) {
            Ok(v) => v,
            Err(e) => {
                println!("{{\"error\": \"{}\"}}",
                         e.replace('"', "\\\""));
                std::process::exit(1);
            }
        };
        let mut ev = Eval::new(fns);
        // python run_file: top-level stmts execute into
        // globals before kernel() is called
        let mut genv: HashMap<String, Val> = HashMap::new();
        if let Err(v) = ev.exec_block(&top, &mut genv) {
            println!("{{\"error\": \"top: {}\"}}", err_text(&v));
            std::process::exit(1);
        }
        for (k, v) in genv { ev.g.insert(k, v); }
        let kf = match ev.fns.get("kernel").cloned() {
            Some(f) => f,
            None => {
                println!("{{\"error\": \"no kernel() defined\"}}");
                std::process::exit(1);
            }
        };
        let mut kenv = HashMap::new();
        let out = match ev.invoke_user(&kf,
                vec![Val::Str(std::rc::Rc::new(input))],
                &mut kenv) {
            Ok(v) => v,
            Err(e) => {
                println!("{{\"error\": \"kernel: {}\"}}",
                         err_text(&e));
                std::process::exit(1);
            }
        };
        match out {
            Val::Err(e) => println!("{{\"error\": \"{}\"}}",
                e.reason.replace('"', "\\\"")),
            v => println!("{}", eval::to_json_pub(&v)),
        }
        return;
    }
    if args.len() >= 2 && args[1] == "call" {
        // kin_core_py door [spec v2.1 endstate]:
        // call <file.kin> <fn_name> <json-args-array>
        // -> JSON result on stdout. top-level stmts
        // run first [same as abi/run]. Err vals and
        // Refusals serialize as {"error": ...}.
        if args.len() < 5 {
            eprintln!("usage: kin_native call <file.kin> \
                       <fn> <json-args>");
            std::process::exit(2);
        }
        let path = &args[2];
        let fname = &args[3];
        let jargs: serde_json::Value =
            match serde_json::from_str(&args[4]) {
                Ok(v) => v,
                Result::Err(e) => {
                    println!("{{\"error\": \"call: bad args json: {}\"}}",
                             e.to_string().replace('"', "\\\""));
                    std::process::exit(1);
                }
            };
        let arglist: Vec<Val> = match &jargs {
            serde_json::Value::Array(a) =>
                a.iter().map(call_arg_val).collect(),
            _ => vec![call_arg_val(&jargs)],
        };
        if !std::path::Path::new(path).is_file() {
            println!("{{\"error\": \"read: not found\"}}");
            std::process::exit(1);
        }
        let mut stack = Vec::new();
        let (fns, top) = match load_program(path, &mut stack) {
            Ok(v) => v,
            Err(e) => {
                println!("{{\"error\": \"{}\"}}",
                         e.replace('"', "\\\""));
                std::process::exit(1);
            }
        };
        let mut ev = Eval::new(fns);
        let mut genv: HashMap<String, Val> = HashMap::new();
        if let Err(v) = ev.exec_block(&top, &mut genv) {
            println!("{{\"error\": \"top: {}\"}}", err_text(&v));
            std::process::exit(1);
        }
        for (k, v) in genv { ev.g.insert(k, v); }
        let f = match ev.fns.get(fname.as_str()).cloned() {
            Some(f) => f,
            None => {
                println!("{{\"error\": \"no fn {}\"}}", fname);
                std::process::exit(1);
            }
        };
        let mut menv = HashMap::new();
        match ev.invoke_user(&f, arglist, &mut menv) {
            Ok(v) => match v {
                Val::Err(e) => println!("{{\"error\": \"{}\"}}",
                    e.reason.replace('"', "\\\"")),
                v => println!("{}", eval::to_json_pub(&v)),
            },
            Err(e) => println!("{{\"error\": \"call: {}\"}}",
                err_text(&e).replace('"', "\\\"")),
        }
        return;
    }
    if args.len() >= 2 && args[1] == "bench" {
        // lang_ab bench protocol [oracle bench parity,
        // spec v2.1]: bench <impl.kin> <casedir>
        //   sorted *.in excl bench.in ->
        //     OUT <fn> <json> per case
        //   BENCH_N x kernel(bench.in) -> BENCH s
        //   MEM VmHWM kb
        if args.len() < 4 {
            eprintln!("usage: kin_native bench <file.kin> \
                       <casedir>");
            std::process::exit(2);
        }
        let path = &args[2];
        let dir = std::path::Path::new(&args[3]);
        let mut stack = Vec::new();
        let (fns, top) = match load_program(path, &mut stack) {
            Ok(v) => v,
            Err(e) => {
                println!("OUT __top__ {{\"error\": \"{}\"}}",
                         e.replace('"', "\\\""));
                std::process::exit(1);
            }
        };
        let mut ev = Eval::new(fns);
        let mut genv: HashMap<String, Val> = HashMap::new();
        if let Err(v) = ev.exec_block(&top, &mut genv) {
            println!("OUT __top__ {{\"error\": \"{}\"}}",
                     err_text(&v).replace('"', "\\\""));
            std::process::exit(1);
        }
        for (k, v) in genv { ev.g.insert(k, v); }
        let kf = match ev.fns.get("kernel").cloned() {
            Some(f) => f,
            None => {
                println!("OUT __top__ {{\"error\": \"no kernel() defined\"}}");
                std::process::exit(1);
            }
        };
        let call_kernel = |ev: &mut Eval, inp: &str| -> Val {
            let mut kenv = HashMap::new();
            match ev.invoke_user(&kf,
                    vec![Val::Str(std::rc::Rc::new(
                        inp.to_string()))], &mut kenv) {
                Ok(v) => v,
                Err(e) => e,
            }
        };
        let mut names: Vec<String> = Vec::new();
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy()
                    .into_owned();
                if n.ends_with(".in") && n != "bench.in" {
                    names.push(n);
                }
            }
        }
        names.sort();
        for n in &names {
            let p = dir.join(n);
            let inp = match std::fs::read_to_string(&p) {
                Ok(t) => t, Result::Err(_) => continue,
            };
            let v = call_kernel(&mut ev, &inp);
            match v {
                Val::Err(e) => println!("OUT {} {{\"error\": \"{}\"}}",
                    n, e.reason.replace('"', "\\\"")),
                v => println!("OUT {} {}", n,
                    eval::to_json_pub(&v)),
            }
        }
        let bench_in = dir.join("bench.in");
        let binp = std::fs::read_to_string(&bench_in)
            .unwrap_or_default();
        let n: u64 = std::env::var("BENCH_N")
            .ok().and_then(|s| s.parse().ok())
            .unwrap_or(1000);
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            let _ = call_kernel(&mut ev, &binp);
        }
        println!("BENCH {:.6}", t0.elapsed().as_secs_f64());
        if let Ok(st) = std::fs::read_to_string("/proc/self/status") {
            for ln in st.lines() {
                if let Some(rest) = ln.strip_prefix("VmHWM:") {
                    println!("MEM {}", rest.trim());
                    break;
                }
            }
        }
        return;
    }
    if args.len() >= 2 && args[1] == "prof" {
        // engine profiler [plan #1]: prof <file.kin>
        // [args...] -- identical to `run`, then dumps
        // per-builtin/edge timing to STDERR:
        //   PROF parse|top|main <secs>
        //   PROF <name> <calls> <secs>   [secs desc]
        // stdout keeps the program's JSON output.
        if args.len() < 3 {
            eprintln!("usage: kin_native prof <file.kin> \
                       [args...]");
            std::process::exit(2);
        }
        let path = &args[2];
        let tp = std::time::Instant::now();
        let mut stack = Vec::new();
        let (all_fns, top) = match load_program(path, &mut stack) {
            Ok(v) => v,
            Err(e) => {
                println!("{{\"error\": \"{}\"}}",
                         e.replace('"', "\\\""));
                std::process::exit(1);
            }
        };
        eprintln!("PROF parse {:.6}",
                  tp.elapsed().as_secs_f64());
        let tt = std::time::Instant::now();
        let mut ev = Eval::new(all_fns);
        ev.prof_on = true;
        let mut genv: HashMap<String, Val> = HashMap::new();
        if let Err(v) = ev.exec_block(&top, &mut genv) {
            println!("{{\"error\": \"top: {}\"}}", err_text(&v));
            std::process::exit(1);
        }
        eprintln!("PROF top {:.6}",
                  tt.elapsed().as_secs_f64());
        for (k, v) in genv { ev.g.insert(k, v); }
        let main_fn = ev.fns.get("main").cloned();
        let tm = std::time::Instant::now();
        let out = match main_fn {
            Some(f) => {
                let margs: Vec<Val> = if f.params.len() == 1 {
                    vec![Val::List(std::rc::Rc::new(
                        std::cell::RefCell::new(
                            args[3..].iter()
                                .map(|s| Val::Str(std::rc::Rc::new(
                                    s.clone())))
                                .collect())))]
                } else { Vec::new() };
                let mut menv = HashMap::new();
                match ev.invoke_user(&f, margs, &mut menv) {
                    Ok(v) => v,
                    Err(e) => {
                        println!("{{\"error\": \"main: {}\"}}",
                                 err_text(&e));
                        std::process::exit(1);
                    }
                }
            }
            None => {
                println!("{{\"error\": \"no fn main\"}}");
                std::process::exit(1);
            }
        };
        eprintln!("PROF main {:.6}",
                  tm.elapsed().as_secs_f64());
        match out {
            Val::Err(e) => {
                println!("{{\"error\": \"{}\"}}",
                    e.reason.replace('"', "\\\""));
            }
            v => println!("{}", eval::to_json_pub(&v)),
        }
        let mut rows: Vec<(&String, &(u64, u128))> =
            ev.prof.iter().collect();
        rows.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
        for (n, (c, ns)) in rows {
            eprintln!("PROF {} {} {:.6}", n, c,
                      *ns as f64 / 1e9);
        }
        return;
    }
    if args.len() < 3 || args[1] != "run" {
        eprintln!("usage: kin_native run <file.kin> [args...] | \
                   kin_native abi <file.kin> | \
                   kin_native call <file.kin> <fn> <json> | \
                   kin_native bench <file.kin> <casedir> | \
                   kin_native prof <file.kin> [args...]");
        std::process::exit(2);
    }
    let path = &args[2];
    let mut stack = Vec::new();
    let (all_fns, top) = match load_program(path, &mut stack) {
        Ok(v) => v,
        Err(e) => {
            println!("{{\"error\": \"{}\"}}",
                     e.replace('"', "\\\""));
            std::process::exit(1);
        }
    };
    let mut ev = Eval::new(all_fns);
    // top-level stmts share global env
    let mut genv: HashMap<String, Val> = HashMap::new();
    if let Err(v) = ev.exec_block(&top, &mut genv) {
        // hard Err -- only Val::Err carriers reach here
        println!("{{\"error\": \"top: {}\"}}", err_text(&v));
        std::process::exit(1);
    }
    // move top-level bindings into ev.g? python-kin top
    // stmts bind into eval globals. exec_block used local
    // env -- merge into self.g for fn visibility.
    for (k, v) in genv { ev.g.insert(k, v); }
    // call main(args)
    let main_fn = ev.fns.get("main").cloned();
    let out = match main_fn {
        Some(f) => {
            // python-kin: main(1 param) gets argv[3:] as a list;
            // main(0 params) gets nothing
            let margs: Vec<Val> = if f.params.len() == 1 {
                vec![Val::List(std::rc::Rc::new(std::cell::RefCell::new(
                    args[3..].iter()
                        .map(|s| Val::Str(std::rc::Rc::new(s.clone())))
                        .collect())))]
            } else { Vec::new() };
            let mut menv = HashMap::new();
            match ev.invoke_user(&f, margs, &mut menv) {
                Ok(v) => v,
                Err(e) => {
                    println!("{{\"error\": \"main: {}\"}}", err_text(&e));
                    std::process::exit(1);
                }
            }
        }
        None => {
            // no main: emit globals? python-kin requires main
            println!("{{\"error\": \"no fn main\"}}");
            std::process::exit(1);
        }
    };
    match out {
        Val::Err(e) => {
            println!("{{\"error\": \"{}\"}}", e.reason.replace('"', "\\\""));
        }
        v => {
            println!("{}", eval::to_json_pub(&v));
        }
    }
}

// `call` arg decode [spec v2.1]: kin_core_py sentinel-
// encodes non-finite floats as {"$kin_nf": tag} because
// strict JSON has no nan/inf literals. decode restores
// Val::Float non-finite; kin edges then refuse/handle
// them exactly as the oracle did.
fn call_arg_val(j: &serde_json::Value) -> Val {
    if let serde_json::Value::Object(m) = j {
        if m.len() == 1 {
            if let Some(serde_json::Value::String(t)) =
                m.get("$kin_nf")
            {
                let f = match t.as_str() {
                    "nan" => f64::NAN,
                    "inf" => f64::INFINITY,
                    "-inf" => f64::NEG_INFINITY,
                    _ => f64::NAN,
                };
                return Val::Float(f);
            }
        }
    }
    match j {
        serde_json::Value::Array(a) => Val::List(std::rc::Rc::new(
            std::cell::RefCell::new(
                a.iter().map(call_arg_val).collect()))),
        serde_json::Value::Object(m) => Val::Dict(std::rc::Rc::new(
            std::cell::RefCell::new(eval::DictV::from_entries(m.iter()
                .map(|(k, v)| (eval::DictKeyV::Str(k.clone()),
                               call_arg_val(v)))
                .collect())))),
        _ => json_v_to_val(j),
    }
}

fn err_text(v: &Val) -> String {
    match v {
        Val::Err(e) => e.reason.clone(),
        _ => format!("{:?}", v),
    }
}
