use std::{
    fs,
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex},
    thread,
    time::Instant,
};

use anyhow::{Context, Result};
use clap::Parser;
use rapidocr_core::{
    config::{InferenceOptions, PipelineConfig},
    model::{model_set_by_name, ModelCache, ModelDownloadMode, DEFAULT_MODEL_SET_NAME},
    RapidOcr,
};
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(about = "True-parallel RapidOCR worker for a directory of panel images")]
struct Args {
    /// Directory of panel images (jpg/png/webp)
    #[arg(short, long)]
    input: PathBuf,
    /// Output JSON path
    #[arg(short, long)]
    output: PathBuf,
    /// Number of worker threads, each with its own ONNX Runtime sessions (intra_threads=1)
    #[arg(short, long, default_value_t = 4)]
    workers: usize,
    /// Directory for ONNX models/dicts (downloaded if missing)
    #[arg(long, default_value = "models")]
    model_dir: PathBuf,
    /// RapidOCR model set name
    #[arg(long, default_value_t = DEFAULT_MODEL_SET_NAME.to_string())]
    model_set: String,
    /// Enable 180-degree direction classifier (slower; default off)
    #[arg(long)]
    with_cls: bool,
    /// Limit number of images (for benchmarks)
    #[arg(long)]
    limit: Option<usize>,
}

#[derive(Debug, Serialize)]
struct OcrLineOut {
    text: String,
    conf: f64,
    bbox: [i32; 4],
}

#[derive(Debug, Serialize)]
struct PanelResult {
    panel_id: String,
    ocr_engine: String,
    ocr_text: String,
    ocr_lines: Vec<OcrLineOut>,
    ocr_conf: f64,
    ocr_chars: usize,
}

fn alnum_count(s: &str) -> usize {
    s.chars().filter(|c| c.is_ascii_alphanumeric()).count()
}

fn ocr_one(ocr: &mut RapidOcr, path: &Path) -> Result<PanelResult> {
    let panel_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let output = ocr
        .run_path(path)
        .with_context(|| format!("OCR failed for {}", path.display()))?;
    let mut lines: Vec<OcrLineOut> = output
        .lines
        .iter()
        .map(|line| {
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for p in line.bbox.points {
                min_x = min_x.min(p[0]);
                min_y = min_y.min(p[1]);
                max_x = max_x.max(p[0]);
                max_y = max_y.max(p[1]);
            }
            OcrLineOut {
                text: line.text.clone(),
                conf: ((line.score as f64) * 100.0 * 10.0).round() / 10.0,
                bbox: [
                    min_x.round() as i32,
                    min_y.round() as i32,
                    max_x.round() as i32,
                    max_y.round() as i32,
                ],
            }
        })
        .collect();
    lines.sort_by_key(|l| (l.bbox[1], l.bbox[0]));
    let ocr_text = lines
        .iter()
        .map(|l| l.text.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let ocr_conf = if lines.is_empty() {
        0.0
    } else {
        let sum: f64 = lines.iter().map(|l| l.conf).sum();
        ((sum / lines.len() as f64) * 10.0).round() / 10.0
    };
    let ocr_chars = alnum_count(&ocr_text);
    Ok(PanelResult {
        panel_id,
        ocr_engine: "rapidocr-rs".to_string(),
        ocr_text,
        ocr_lines: lines,
        ocr_conf,
        ocr_chars,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.workers == 0 {
        anyhow::bail!("--workers must be >= 1");
    }
    let pipeline = if args.with_cls {
        PipelineConfig::full()
    } else {
        PipelineConfig::without_cls()
    };
    let model_set = model_set_by_name(&args.model_set)
        .with_context(|| format!("unknown model set {:?}", args.model_set))?;
    let cache = ModelCache::new(&args.model_dir);
    let ensure_start = Instant::now();
    cache.ensure_model_set_for_pipeline(model_set, pipeline, ModelDownloadMode::Missing)?;
    eprintln!(
        "models ready ({:?}): {:.1}s",
        args.model_set,
        ensure_start.elapsed().as_secs_f64()
    );

    let mut paths: Vec<PathBuf> = fs::read_dir(&args.input)
        .with_context(|| format!("reading input dir {}", args.input.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && matches!(
                    p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                    Some("jpg") | Some("jpeg") | Some("png") | Some("webp")
                )
        })
        .collect();
    paths.sort();
    if let Some(limit) = args.limit {
        paths.truncate(limit);
    }
    if paths.is_empty() {
        anyhow::bail!("no images found in {}", args.input.display());
    }
    let total = paths.len();
    eprintln!("parocr: {} images, {} workers", total, args.workers.min(total));

    let cfg_base = cache
        .config_for(model_set)
        .with_pipeline(pipeline)
        .with_inference_options(
            InferenceOptions::new()
                .with_intra_threads(1)
                .with_inter_threads(1)
                .with_parallel_execution(false),
        );

    let queue = Arc::new(Mutex::new(paths.into_iter()));
    let (tx, rx) = mpsc::channel::<(usize, Result<PanelResult>)>();
    let t0 = Instant::now();
    let workers = args.workers.min(total);
    let mut handles = Vec::new();
    for _ in 0..workers {
        let queue = Arc::clone(&queue);
        let tx = tx.clone();
        let cfg = cfg_base.clone();
        handles.push(thread::spawn(move || {
            let mut ocr = match RapidOcr::from_config(cfg) {
                Ok(o) => o,
                Err(e) => {
                    let _ = tx.send((usize::MAX, Err(anyhow::anyhow!("worker init failed: {e}"))));
                    return;
                }
            };
            loop {
                let path_opt = {
                    let mut guard = match queue.lock() {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                    guard.next()
                };
                let Some(path) = path_opt else { break };
                let path_clone = path.clone();
                let res = ocr_one(&mut ocr, &path_clone);
                if tx.send((0, res)).is_err() {
                    break;
                }
            }
        }));
    }
    drop(tx);

    let mut results = Vec::with_capacity(total);
    let mut errors = 0usize;
    let mut done = 0usize;
    for (_flag, res) in rx {
        done += 1;
        match res {
            Ok(r) => results.push(r),
            Err(e) => {
                errors += 1;
                eprintln!("error: {e:#}");
            }
        }
        if done % 50 == 0 || done == total {
            eprintln!
                ("ocr {}/{} elapsed={:.1}s panels/s={:.2}", done, total, t0.elapsed().as_secs_f64(), done as f64 / t0.elapsed().as_secs_f64().max(0.001));
        }
    }
    for h in handles {
        let _ = h.join();
    }
    results.sort_by(|a, b| a.panel_id.cmp(&b.panel_id));
    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).ok();
        }
    }
    fs::write(&args.output, serde_json::to_string_pretty(&results)?)
        .with_context(|| format!("writing {}", args.output.display()))?;
    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "DONE panels={} errors={} elapsed={:.1}s panels/s={:.2} output={}",
        results.len(),
        errors,
        elapsed,
        results.len() as f64 / elapsed.max(0.001),
        args.output.display()
    );
    Ok(())
}
