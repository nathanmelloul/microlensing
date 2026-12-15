 ▐▛███▛█   Claude Code v2.1.347
▝▜██████▀  Opus 5.5 · Claude Pro
 ▝▝   ▝▝   ~/Documents/microlensing/scripts

▎ [✻] [✻] [✻] · Share Claude Code and earn $10 in usage credits · /passes

❯ I think I already applied the patch, because git patch did not provide a      
  response after running it.                                                    
  What to run                                                                   
  Apply the patch with git apply gfx1010-attention-fix.patch from the repo      
  root.                                                                         
  Remove HIP_VISIBLE_DEVICES="" from the run script.                            
  Run python scripts/gpu_softmax_diag.py. You should see:                       
  fused above 0 (this is the known fault)                                       
  decomposed at 0                                                               
  layer at 0                                                                    
  warp_size 32                                                                  
                                                                                
  If a 7.0 is left in the sentinel test's output, the kernel is skipping        
  elements. That would mean the warp-size theory is right after all, so send me 
  the output.                                                                   
                                                                                
  Run --repeats 30000 --only decomposed,layer. If both still show 0, the fault  
  rate is likely below about 1 in 10,000 calls.                                 
  Separately, add amdgpu.cwsr_enable=0 to the kernel boot settings, reboot, and 
  run with --only fused again. If the fault disappears, CWSR was the cause,     
  and the patch stays as a backstop.                                            

● git apply prints nothing when it succeeds, so that's probably right. I'll
  check.

  Ran 1 shell command (ctrl+o to expand)

● The patch is applied and verified against the three changed files. I'm
  locating where HIP_VISIBLE_DEVICES="" gets set next. · summary

  Ran 1 shell command (ctrl+o to expand)

● No script in the repo sets HIP_VISIBLE_DEVICES. I'll check your shell
  environment and the memory note about the CPU workaround.

  Listed 1 directory (ctrl+o to expand)

● HIP_VISIBLE_DEVICES isn't set in your shell or in any rc file or script. It
  was only added to individual commands, so there's nothing to remove. Next I'll
  run the diagnostic on the GPU.

  Ran 1 shell command (ctrl+o to expand)

● The patch is applied. git apply prints nothing when it succeeds, and a reverse
  check confirms the changes to transformer.py, train.py and the new
  scripts/gpu_softmax_diag.py are in your working tree.

  You can skip the step about removing HIP_VISIBLE_DEVICES="". It isn't in your
  shell, your rc files or any script in the repo. It was only put in front of
  individual commands, so the GPU is already visible as long as you leave it
  off.

  I've started python scripts/gpu_softmax_diag.py on the GPU with the default
  3,000 repeats. It's been running for over 10 minutes and is still going in the
  background. Its output only appears when it finishes, and I'll report the
  result then. If the run is clean, I'll follow up with the --repeats 30000 
  --only decomposed,layer run.

  The CWSR test (adding amdgpu.cwsr_enable=0 to the kernel boot settings,
  rebooting, then running --only fused) needs your machine's boot configuration
  changed and a reboot. Once these runs are done, I can tell you exactly what to
  edit in GRUB, or you can do it yourself.

✻ Churned for 10m 19s · done 7:01 PM

※ recap: The goal is to fix the GPU softmax NaN fault so training can run on your GPU; the patch is applied and the GPU diagnostic is running in the background. Next, I'll report its result, then run the 30,000-repeat test. (turn off recaps in /config)

● Background command "Run GPU softmax diagnostic with default settings"
  completed (exit code 0)

  Read 1 file (ctrl+o to expand)

● The patched code ran with no faults, but neither did the unpatched control, so
  this run doesn't tell us whether the patch works.

  device RX 5700 XT  gfx1010:xnack-  warp_size 32
  amdgpu cwsr_enable=1
  scores [64,4,265,265] fp32, 3000 repeats each
  fused      bad calls 0/3000   381s
  sentinel   bad calls 0/3000   388s
  decomposed bad calls 0/3000   380s
  layer      bad calls 0/3000   151s

  - The control (fused) didn't fail. You expected it to show faults. At the
    roughly 0.3% NaN rate seen earlier, 3,000 calls should produce about 9 bad
    ones, and getting none by chance is about 1 in 10,000. So the fault didn't
    happen in this session at all.
  - warp_size is 32 and the sentinel test is clean, with no leftover 7.0 values.
    That points away from the warp-size theory.
  - cwsr_enable is still 1, so the CWSR boot change hasn't been made yet.

  Running --repeats 30000 --only decomposed,layer would take about 90 minutes of
  GPU time. While the control isn't failing, two zeros from it wouldn't show
  anything. The useful next step is to make fused fail again. Some differences
  from the original failing case could explain why it didn't:
  - The original shape was [256, 264, 264] with no padding; this run used 265
    tokens with padded keys.
  - The original runs fed the GPU constant input.
  - Something else may have been using the GPU at the time, like the desktop or
    a training run. CWSR only matters when the GPU switches between jobs
    mid-task, which ties in with your CWSR theory.

  Should I run --only fused again in a way that matches the original failing
  case, before the long 30,000-repeat run? That means a few thousand repeats,
  ideally while something else uses the GPU, and it takes about 6–10 minutes.

✻ Baked for 13s · done 7:13 PM

※ recap: You're testing whether the patch stops the GPU's NaN faults; it's applied, but the unpatched control didn't fail either, so the test proved nothing. Next: rerun the control in the original failing setup to make it fail again. (turn off recaps in /config)

❯ What would the performance impact of turning --only fused on or off? What is  
  actually being changed?                                                       

  Ran 1 shell command (ctrl+o to expand)

● --only fused doesn't change anything in your pipeline. It's an option of the
  diagnostic script that picks which of its four tests to run, so it has no
  effect on training or inference. The actual change is the patch, and on CPU,
  where your runs happen now, it changes almost nothing.

  What --only does

  scripts/gpu_softmax_diag.py runs up to four tests, each repeated thousands of
  times on the GPU and compared with a CPU result:

  ┌────────────┬─────────────────────────────────────────────────────────────┐
  │    Test    │                        What it runs                         │
  ├────────────┼─────────────────────────────────────────────────────────────┤
  │ fused      │ Stock torch.softmax, the kernel suspected of producing NaN. │
  │            │  This is the control.                                       │
  ├────────────┼─────────────────────────────────────────────────────────────┤
  │ sentinel   │ The same kernel, writing into a buffer pre-filled with 7.0, │
  │            │  to catch elements it skips.                                │
  ├────────────┼─────────────────────────────────────────────────────────────┤
  │ decomposed │ The replacement softmax added by the patch.                 │
  ├────────────┼─────────────────────────────────────────────────────────────┤
  │ layer      │ One patched encoder layer, forward and backward.            │
  └────────────┴─────────────────────────────────────────────────────────────┘

  --only fused just means "run the first test only." Nothing in the model or
  training code reads that option.

  What the patch changes

  1. transformer.py: a new EncoderLayer replaces nn.TransformerEncoderLayer
     - It has the same parameters, so existing checkpoints load unchanged.
     - On CPU (or NVIDIA) it calls the stock layer unchanged. Your CPU runs
       execute exactly the same code as before.
     - Only on a ROCm GPU does it compute attention step by step. It builds the
       scores, adds the mask, and does softmax as max → exp → sum → divide.
       These are the operations that tested clean, and the fused softmax kernel
       is never used. It also skips PyTorch's eval-time fast path, which uses
       the same fused kernel.
     - The result is mathematically the same softmax. Rows that are entirely
       padding come out as 0 instead of NaN.
  2. train.py: a guard against bad training steps
     - If the loss or gradient norm is NaN or infinite, that update is skipped
       and a warning is logged.
     - If more than max(5, 1% of steps) are skipped in one epoch, training stops
       with an error instead of quietly drifting.
     - This applies on every device, CPU included.

  Performance impact

  - CPU: effectively none. The attention code is unchanged. The guard forces the
    GPU or CPU to finish each step before checking the loss, but loss.item()
    already does that a few lines later.
  - GPU: probably slower in the attention step, but I haven't measured it. The
    fused kernel reads the [64, 4, 265, 265] score tensor once. The step-by-step
    version launches about 4–5 kernels, passes over that tensor several times,
    and keeps more copies of it, each about 72 MB. That costs both time and
    memory in backward. Attention is only part of a training step, though, so
    the cost per step should be smaller.
  - The diagnostic timings can't settle this. fused and decomposed both took
    about 380 s, but almost all of that was copying each result to the CPU and
    checking it.

  The way to know is to time a real training step on the GPU (batch 64) with the
  patched layer and the stock layer, and compare against your CPU figure of
  0.68 s at 6 threads. That takes a few minutes. It also tells you whether the
  GPU is worth using, even if the NaN fault turns out to be fixed.

  Should I time a real training step on the GPU, patched layer against stock
  layer, alongside your 0.68 s CPU figure?

✻ Sautéed for 21s · done 7:41 PM

❯ Should I stop other graphical applications, such as chrome, when training on  
  gpu?Can you run real, sufficient training on the GPU, without the patches for 
  CWSR                                                                          

∷ Interrupted · What should Claude do instead?

❯ Should I stop other graphical applications, such as chrome, when training on  
  gpu? Next, can you run real, sufficient training on the GPU, without the      
  patches for CWSR, to make sure it's accurate enough for the model?            

  Ran 1 shell command (ctrl+o to expand)

● There's a CPU-trained detector from the same dataset in the archive. That's a
  good reference for comparison. I'll look at it, the resume script and the
  training config.

  Ran 2 shell commands (ctrl+o to expand)

∷ Interrupted · What should Claude do instead?

❯ Should I stop other graphical applications, such as chrome, when training on  
  gpu?                                                                          

● You don't have to, and for the accuracy test I'd suggest you don't.

  Why closing Chrome could help
  - If the RX 5700 XT also drives your monitor, Chrome draws pages and plays
    video on it. Training then has to share the GPU. Each time the desktop needs
    it, the driver pauses the running training work and saves its state; that's
    CWSR (compute wave save/restore). If the CWSR theory is right, this sharing
    is what triggers the NaN faults. A quiet desktop would also explain why
    fused showed no faults today.
  - Chrome also uses some of the 8 GB of video memory. Right now only 7% is in
    use, so memory isn't a concern for this model.

  Why it isn't needed
  - The patched attention never calls the softmax kernel that was faulting.
  - The new check in train.py skips any step whose loss or gradient comes out as
    NaN or infinite. If bad steps pile up, it stops training with an error, so
    a bad run can't produce a quietly corrupted model.
  - Closing Chrome wouldn't stop the GPU from switching anyway, because your
    desktop is still drawn on the same card.

  My suggestion
  - For the validation training run: use the computer as you normally would,
    Chrome included. That tests the patch under the conditions it will actually
    face, and a pass means more.
  - For later long runs: closing heavy GPU users, like Chrome tabs playing
    video, is a reasonable precaution, but it doesn't affect whether the results
    are correct.

  When you're ready, I can start the GPU training run. Your CPU-trained detector
  from the same data is in data/archive/v1.1-cpu-run/: best at epoch 11,
  validation AUC 0.9903, true-positive rate 0.866 at a 1% false-positive rate.
  That gives a direct accuracy comparison.

✻ Cooked for 11s · done 7:46 PM

※ recap: We're getting detector training working on your GPU; the attention patch is applied and the GPU diagnostic came back clean. Next, I can start a GPU training run and compare it with your CPU-trained detector, once you say go. (turn off recaps in /config)

❯ Currently, do you generate the injection events one by one per light curve    
  per training run? This is what a previous model said: Simulations run on the  
  CPU. sbi trains its neural density estimator on the GPU (pass device="cuda"), 
  but generating MulensModel light curves happens on the CPU. Simulating your   
  training set ahead of time with multiprocessing will probably speed things up 
  more than any GPU setting. I want to test different GPU configurations to     
  narrow down the issue, but its often hung on non-gpu operations. Can you come 
  up with a system to batch these operations, so a set may be generated on a    
  certain dataset, and come out new every single time. And then we have the     
  option to compare model efficiency on the same dataset.                       

● I'll look at how datasets, training and the posterior stage generate their
  simulations now.

  Ran 9 shell commands (ctrl+o to expand)

● No, nothing is simulated one light curve at a time during training. The
  previous model's advice is already how the detector datasets work, but there
  are three real gaps.

  What happens now
  - Detector data is simulated ahead of time, in parallel. romanlens dataset
    simulates train, validation and test (30,000 / 5,000 / 10,000 windows) with
    10 worker processes. That took 131 s and the result is saved to disk.
    Training only reads those files. I timed the loader at about 2 s per epoch,
    so it isn't what slows training down.
  - It never comes out new. Every example's random seed comes from the fixed
    seed: 20261212 in the config, so regenerating gives exactly the same data.
    The same seed also controls training, so you can't change one without the
    other.
  - The posterior stage is where the CPU time goes. It simulates 62,000 light
    curves on the spot at about 37 per second, roughly 28 minutes. It runs them
    through the current detector and saves only the detector's output. The
    simulations are then discarded, so every new detector pays those 28 minutes
    again.
  - There's also a caching bug. If data/processed/sbi/sbi.npz exists, the
    posterior stage reuses it even when the detector has changed, so the
    posterior can be trained on an old detector's output. That's why that folder
    had to be deleted by hand earlier.

  Proposed system
  1. Named data sets. romanlens dataset --new would draw a fresh random seed
     each time and write data/sets/<id>/. It would hold train, validation and
     test plus the 62,000 posterior simulations as raw light curves, with a
     manifest of the seed, config, counts and timing. --seed N recreates a set
     exactly.
     - Each set is about 4.5 GB and about 30 minutes of CPU, paid once. You have
       about 140 GB free.
     - The train/test split of TESS stars stays fixed, because it lives in the
       background star bank. New sets can't leak test stars into training.
  2. Training runs tied to a set. romanlens train --data <id> --run <name> would
     write to runs/<id>/<name>/, with a manifest of:
     - device, torch and HIP versions, cwsr_enable, and the HSA/AMD environment
       variables;
     - whether the patched attention was used;
     - seconds per epoch and number of skipped steps.
       Training would get its own seed, separate from the data seed.
  3. Posterior from stored simulations. The posterior stage would only run the
     stored simulations through that run's detector, then train the posterior
     network. That should take seconds to minutes on the GPU. Results are saved
     inside the run folder, which removes the caching bug.
  4. romanlens compare --data <id>. One table for every run on a set: test AUC,
     true-positive rate at 1% false positives, validation loss, time per epoch,
     skipped steps, and how far each run's test predictions differ from a
     reference run.

  What "accurate enough" can mean

  A GPU run will never match a CPU run exactly. Floating-point arithmetic runs
  in a different order, so even two CPU runs with different training seeds end
  up slightly different. The fair test is to train two or three CPU runs with
  different training seeds on one set to see the normal spread, and accept the
  GPU if its results fall inside that spread.

  Your current data can be registered as the first set (seed 20261212) without
  regenerating it. Your archived CPU detector (validation AUC 0.9903) then
  becomes a reference run for free.

  Scope

  This touches dataset.py, posterior.py, train.py, cli.py and the evaluation
  code that finds data paths. Commands without --data keep working exactly as
  now. I won't commit anything until you've reviewed it.

  Should I build this system as described and register your current data and the
  archived CPU detector as the first set and reference run?

✻ Baked for 1m 28s · done 8:01 PM

❯ yes, build it and register the current set                                    
● I'll read the remaining files the change touches before writing anything.

  Ran 3 shell commands (ctrl+o to expand)

● Before registering, I'll confirm the current config still matches the one that
  generated the existing data.

  Ran 1 shell command (ctrl+o to expand)

● The config is identical to the one that generated the data, and the simulator
  code is older than the data, so registering is safe. I'll check what the tests
  rely on.

  Ran 1 shell command (ctrl+o to expand)

● I have what I need. Next I'll edit dataset.py: a separate background split for
  the posterior simulations, a guard so finished sets can't be overwritten, and
  a generator for the posterior windows.

● Update(~/Documents/microlensing/src/romanlens/dataset.py)
  ⎿  Added 18 lines, removed 2 lines
       81      return out
       82 
       83 
       84 +def _refuse_if_frozen(out_dir: Path) -> None:                 
       85 +    """Finished data sets (sets.py) are read-only: never simul
          +ate over one of their splits."""                              
       86 +    man = Path(out_dir).resolve().parent / "manifest.json"    
       87 +    if man.exists() and json.loads(man.read_text()).get("statu
          +s") == "complete":                                            
       88 +        raise RuntimeError(f"{out_dir} belongs to the finished
          + data set '{man.parent.name}', which is "                     
       89 +                           "read-only. Make a new set with `ro
          +manlens dataset --new`.")                                     
       90 +                                                              
       91 +                                                              
       92  def generate_split(cfg, split: str, classes: np.ndarray, out_d
           ir: Path, workers: int,
       85 -                   chunk: int = 32) -> Path:                  
       86 -    """Simulate ``len(classes)`` examples into ``out_dir`` usi
          -ng a process pool."""                                         
       93 +                   chunk: int = 32, bank_split: str | None = N
          +one) -> Path:                                                 
       94 +    """Simulate ``len(classes)`` examples into ``out_dir`` usi
          +ng a process pool.                                            
       95 +                                                              
       96 +    ``split`` names the seed stream (``example_rng``); ``bank_
          +split`` the background stars drawn                            
       97 +    from (default: the same name; the posterior simulations us
          +e their own seed streams on the                               
       98 +    train / test stars).                                      
       99 +    """                                                       
      100      from .roman import RomanSurvey
      101 +    bank_split = bank_split or split                          
      102 +    out_dir = Path(out_dir)                                   
      103 +    _refuse_if_frozen(out_dir)                                
      104      out_dir.mkdir(parents=True, exist_ok=True)
      105      n = len(classes)
      106      L = RomanSurvey(cfg["roman"], int(cfg["simulation"]["patch
           "])).n_cells

● Update(~/Documents/microlensing/src/romanlens/dataset.py)
  ⎿  Added 2 lines, removed 2 lines
      126          done += len(res)
      127 
      128      if workers <= 1:
      129 -        _init_worker(cfg_dict, split)                         
      129 +        _init_worker(cfg_dict, bank_split)                    
      130          for ch in chunks:
      131              _store(_work(split, ch))
      132      else:
      133          with ProcessPoolExecutor(max_workers=workers, initiali
           zer=_init_worker,
      134 -                                 initargs=(cfg_dict, split)) a
          -s pool:                                                       
      134 +                                 initargs=(cfg_dict, bank_spli
          +t)) as pool:                                                  
      135              futs = [pool.submit(_work, split, ch) for ch in ch
           unks]
      136              last = time.time()
      137              for fut in as_completed(futs):

● Update(~/Documents/microlensing/src/romanlens/dataset.py)
  ⎿  Added 29 lines, removed 7 lines
      147      meta["seed"] = int(cfg["seed"])
      148      meta.to_parquet(out_dir / "meta.parquet", index=False)
      149      with open(out_dir / "info.json", "w") as fh:
      150 -        json.dump({"n": n, "n_cells": L, "split": split, "seco
          -nds": time.time() - t0}, fh, indent=1)                        
      150 +        json.dump({"n": n, "n_cells": L, "split": split, "bank
          +_split": bank_split,                                          
      151 +                   "seconds": time.time() - t0}, fh, indent=1)
      152      log.info("%s: wrote %d examples to %s in %.0fs", split, n,
            out_dir, time.time() - t0)
      153      return out_dir
      154 
      155 
      155 -def build_datasets(cfg, splits=("train", "val", "test")) -> No
          -ne:                                                           
      156 +def detector_split(cfg, split: str, out_dir: Path, workers: in
          +t) -> Path:                                                   
      157 +    """One detector split (train / val / test) with the config
          +ured class mix."""                                            
      158      s = cfg["simulation"]
      159 +    n = int(s[f"n_{split}"])                                  
      160 +    rng = np.random.default_rng([int(cfg["seed"]), SPLIT_IDS[s
          +plit], 999_999_999])                                          
      161 +    classes = class_schedule(dict(s["class_mix"]), n, rng)    
      162 +    return generate_split(cfg, split, classes, out_dir, worker
          +s)                                                            
      163 +                                                              
      164 +                                                              
      165 +# (seed stream, background split, size key in ``posterior``) o
          +f the posterior simulations                                   
      166 +SBI_SPLITS = (("sbi", "train", "n_sims"), ("sbi_test", "test",
          + "n_test_sims"))                                              
      167 +                                                              
      168 +                                                              
      169 +def sbi_split(cfg, seed_split: str, bank_split: str, n: int, o
          +ut_dir: Path, workers: int) -> Path:                          
      170 +    """Detectable single-lens windows for the posterior, drawn
          + from ``posterior.train_weights``.                            
      171 +                                                              
      172 +    Same class schedule and per-example seeds as ``posterior.s
          +imulate_summaries``, so a stored                              
      173 +    split holds exactly the light curves that function would s
          +imulate (stored as float16, like                              
      174 +    the detector's training data).                            
      175 +    """                                                       
      176 +    rng = np.random.default_rng([int(cfg["seed"]), SPLIT_IDS[s
          +eed_split], 999_999_999])                                     
      177 +    classes = class_schedule(dict(cfg["posterior"]["train_weig
          +hts"]), n, rng)                                               
      178 +    return generate_split(cfg, seed_split, classes, out_dir, w
          +orkers, chunk=16, bank_split=bank_split)                      
      179 +                                                              
      180 +                                                              
      181 +def build_datasets(cfg, splits=("train", "val", "test")) -> No
          +ne:                                                           
      182      root = cfg.path("datasets")
      158 -    workers = int(s["workers"]) or os.cpu_count() or 1        
      183 +    workers = int(cfg["simulation"]["workers"]) or os.cpu_coun
          +t() or 1                                                      
      184      for split in splits:
      160 -        n = int(s[f"n_{split}"])                              
      161 -        rng = np.random.default_rng([int(cfg["seed"]), SPLIT_I
          -DS[split], 999_999_999])                                      
      162 -        classes = class_schedule(dict(s["class_mix"]), n, rng)
      163 -        generate_split(cfg, split, classes, root / split, work
          -ers)                                                          
      185 +        detector_split(cfg, split, root / split, workers)     
      186 
      187 
      188  # ------------------------------------------------------------
           ---------------

● Now the attention switch in transformer.py, so GPU experiments can force the
  stock or the step-by-step attention:

● Update(~/Documents/microlensing/src/romanlens/models/transformer.py)
  ⎿  Added 29 lines
      33      return t.is_cuda and torch.version.hip is not None
      34 
      35 
      36 +# Which attention EncoderLayer computes (``model.attention`` in
         + the config):                                                  
      37 +#   auto        decomposed on ROCm GPUs, stock everywhere else 
      38 +#   stock       always torch's own layer (fused softmax kernel;
         + for GPU fault experiments)                                    
      39 +#   decomposed  always the explicit max/exp/sum/div path (any d
         +evice)                                                         
      40 +ATTENTION_MODES = ("auto", "stock", "decomposed")              
      41 +_attention_mode = "auto"                                       
      42 +                                                               
      43 +                                                               
      44 +def set_attention_mode(mode: str) -> None:                     
      45 +    global _attention_mode                                     
      46 +    if mode not in ATTENTION_MODES:                            
      47 +        raise ValueError(f"model.attention must be one of {ATTE
         +NTION_MODES}, got {mode!r}")                                   
      48 +    _attention_mode = mode                                     
      49 +                                                               
      50 +                                                               
      51 +def attention_path(device) -> str:                             
      52 +    """'stock' or 'decomposed': what EncoderLayer computes on `
         +`device`` in the current mode."""                              
      53 +    if _attention_mode != "auto":                              
      54 +        return _attention_mode                                 
      55 +    rocm = torch.device(device).type == "cuda" and torch.versio
         +n.hip is not None                                              
      56 +    return "decomposed" if rocm else "stock"                   
      57 +                                                               
      58 +                                                               
      59 +def _use_decomposed(t: torch.Tensor) -> bool:                  
      60 +    if _attention_mode != "auto":                              
      61 +        return _attention_mode == "decomposed"                 
      62 +    return _on_rocm(t)                                         
      63 +                                                               
      64 +                                                               
      65  def decomposed_softmax(scores: torch.Tensor, dim: int = -1) ->
          torch.Tensor:
      66      """Softmax built from max / exp / sum / div instead of the 
          fused softmax kernel.
      67 

● Update(~/Documents/microlensing/src/romanlens/models/transformer.py)
  ⎿  Added 1 line, removed 1 line
       94      """
       95 
       96      def forward(self, src, src_mask=None, src_key_padding_mask
           =None, is_causal=False):
       97 -        if not _on_rocm(src):                                 
       97 +        if not _use_decomposed(src):                          
       98              return super().forward(src, src_mask=src_mask, src
           _key_padding_mask=src_key_padding_mask,
       99                                     is_causal=is_causal)
      100          x = src

● Next, train.py: a training seed separate from the data seed, plus skipped
  steps and total time recorded in the history.

● Bash(cd /home/throne/Documents/microlensing && python3 - <<'EOF'
      from pathlib import Path…)
  ⎿  84:    t_seed = int(cfg["seed"]) if t_cfg.get("seed") is None else int
     (t_cfg["seed"])
     85:    torch.manual_seed(t_seed)
     … +13 lines (ctrl+o to expand)
  ⎿  Shell cwd was reset to /home/throne/Documents/microlensing/scripts
  ⎿  Updated ~/Documents/microlensing/src/romanlens/train.py +9 -4
      79 
      80  def train_detector(cfg) -> dict:
      81      t_cfg = cfg["train"]
      82 -    torch.manual_seed(int(cfg["seed"]))                        
      83 -    np.random.seed(int(cfg["seed"]) % (2**32))                 
      82 +    # train.seed (initial weights, batch order) defaults to the
         + data seed; set it to repeat a run                             
      83 +    # on the same data with a different initialisation.        
      84 +    t_seed = int(cfg["seed"]) if t_cfg.get("seed") is None else
         + int(t_cfg["seed"])                                            
      85 +    torch.manual_seed(t_seed)                                  
      86 +    np.random.seed(t_seed % (2**32))                           
      87      if int(t_cfg.get("num_threads", 0)) > 0:
      88          torch.set_num_threads(int(t_cfg["num_threads"]))
      89      device = resolve_device(str(t_cfg["device"]))
     ...
      100      class_w = torch.tensor(counts.sum() / (len(counts) * np.ma
           ximum(counts, 1)), dtype=torch.float32,
      101                             device=device)
      102      bs = int(t_cfg["batch_size"])
      100 -    g = torch.Generator().manual_seed(int(cfg["seed"]))       
      103 +    g = torch.Generator().manual_seed(t_seed)                 
      104      train_loader = DataLoader(train_ds, batch_size=bs, shuffle
           =True, drop_last=True, generator=g)
      105      val_loader = DataLoader(val_ds, batch_size=2 * bs, shuffle
           =False)
      106      opt = torch.optim.AdamW(model.parameters(), lr=float(t_cfg
           ["lr"]),
     ...
      149          val = evaluate_loader(model, val_loader, class_w, aux_
           w, device)
      150          rec = {"epoch": epoch, "train_loss": run / len(train_l
           oader), "train_cls": run_c / len(train_loader),
      151                 "train_aux": run_a / len(train_loader), **{f"va
           l_{k}": v for k, v in val.items()},
      149 -               "lr": sched.get_last_lr()[0], "seconds": time.t
          -ime() - t_ep}                                                 
      152 +               "lr": sched.get_last_lr()[0], "seconds": time.t
          +ime() - t_ep, "skipped_steps": skipped}                       
      153          history.append(rec)
      154          log.info("epoch %d: train %.4f | val loss %.4f cls %.4
           f aux %.4f acc %.4f auc %.5f tpr@1e-2 %.4f (%.0fs)",
      155                   epoch, rec["train_loss"], val["loss"], val["l
           oss_cls"], val["loss_aux"], val["acc"],
     ...
      167                  break
      168      ckpt = torch.load(ckpt_path, map_location="cpu", weights_o
           nly=False)
      169      ckpt["history"] = history
      170 +    ckpt["train_seconds"] = time.time() - t_start             
      171 +    ckpt["train_seed"] = t_seed                               
      172      torch.save(ckpt, ckpt_path)
      173      rep = cfg.path("reports")
      174      rep.mkdir(parents=True, exist_ok=True)

● Now posterior.py: encode the stored simulations when a set has them, and only
  reuse encoded features made by the same detector.

● Bash(cd /home/throne/Documents/microlensing && python3 - <<'EOF'
      from pathlib import Path…)
  ⎿  13:from __future__ import annotations
     15:import json
     16:import logging
     … +8 lines (ctrl+o to expand)
  ⎿  Shell cwd was reset to /home/throne/Documents/microlensing/scripts
  ⎿  Updated ~/Documents/microlensing/src/romanlens/posterior.py +50 -15
      29  import torch
      30  import torch.nn as nn
      31 
      32 -from .dataset import _init_worker, _work, class_schedule, SPLIT
         -_IDS                                                           
      33 -from .models.predict import predict_arrays, resolve_device, sum
         -mary_features                                                  
      32 +from .dataset import SBI_SPLITS, WindowDataset, _init_worker, _
         +work, class_schedule, SPLIT_IDS                                
      33 +from .models.predict import predict_arrays, predict_dataset, re
         +solve_device, summary_features                                 
      34  from .models.transformer import load_detector
      35  from .priors import N_THETA, single_lens_prior
      36 
     ...
       92      return theta, feats, probs, pd.DataFrame(metas)
       93 
       94 
       95 +def encode_stored(model, split_dir: Path, device="cpu"):      
       96 +    """Encode a stored posterior split (``dataset.sbi_split``)
          + with the detector: no simulation."""                         
       97 +    ds = WindowDataset(split_dir, in_memory=False)            
       98 +    pred = predict_dataset(model, ds, batch_size=256, device=d
          +evice)                                                        
       99 +    return ds.theta.astype(np.float32), summary_features(pred)
          +, pred["probs"].astype(np.float32), ds.meta                   
      100 +                                                              
      101 +                                                              
      102 +def sbi_dir(cfg) -> Path:                                     
      103 +    """Where encoded (theta, x) pairs go: ``paths.sbi`` (a run
          +'s own folder) or next to the datasets."""                    
      104 +    if cfg["paths"].get("sbi"):                               
      105 +        return cfg.path("sbi")                                
      106 +    return cfg.path("datasets").parent / "sbi"                
      107 +                                                              
      108 +                                                              
      109 +def file_sha1(path: Path) -> str:                             
      110 +    import hashlib                                            
      111 +    h = hashlib.sha1()                                        
      112 +    with open(path, "rb") as fh:                              
      113 +        for block in iter(lambda: fh.read(1 << 20), b""):     
      114 +            h.update(block)                                   
      115 +    return h.hexdigest()                                      
      116 +                                                              
      117 +                                                              
      118  # ------------------------------------------------------------
           ---------------
      119  # Posterior training and use
      120  # ------------------------------------------------------------
           ---------------
     ...
      201  def train_posterior(cfg) -> Path:
     … +46 lines (ctrl+o to expand)
  ⎿  Updated ~/Documents/microlensing/src/romanlens/eval/calibration.py +3
     -3
      33      s = float(pc["pi_E_scale"])
      34      levels = [float(x) for x in cfg["evaluation"]["coverage_lev
          els"]]
      35      n_samples = int(n_samples or pc["n_samples"])
      36 -    sbi_dir = cfg.path("datasets").parent / "sbi"              
      37 -    z = np.load(sbi_dir / "sbi_test.npz")                      
      38 -    meta = pd.read_parquet(sbi_dir / "sbi_test_meta.parquet")  
      36 +    d = sbi_dir(cfg)                                           
      37 +    z = np.load(d / "sbi_test.npz")                            
      38 +    meta = pd.read_parquet(d / "sbi_test_meta.parquet")        
      39      theta, x = z["theta"].astype(np.float32), z["x"].astype(np.
          float32)
      40      posterior, _ = load_posterior(cfg.path("models") / "posteri
          or.pt")
      41      prior = single_lens_prior(cfg, "train_weights")

● Bash(cd /home/throne/Documents/microlensing && sed -i 's/^from ..posterior
      import load_posterior, physical_weights, sample_posterior$/from
      ..posterior import load_po…)
  ⎿  23:from ..posterior import load_posterior, physical_weights, sample_po
     sterior, sbi_dir
     23:from ..posterior import load_posterior, physical_weights, sample_po
     … +2 lines (ctrl+o to expand)
  ⎿  Shell cwd was reset to /home/throne/Documents/microlensing/scripts
  ⎿  Updated ~/Documents/microlensing/src/romanlens/eval/calibration.py +1
     -1
      20  import torch
      21 
      22  from ..physics import lens_quantities
      23 -from ..posterior import load_posterior, physical_weights, sampl
         -e_posterior                                                    
      23 +from ..posterior import load_posterior, physical_weights, sampl
         +e_posterior, sbi_dir                                           
      24  from ..priors import N_THETA, THETA_LABELS, THETA_NAMES, single
          _lens_prior, theta_to_physical
      25  from .metrics import central_interval_coverage, roc_auc, sbc_ra
          nks
      26 

● The evaluation stage has the same stale-cache problem with its saved
  predictions, so I'm tying those to the detector too.

● Bash(cd /home/throne/Documents/microlensing && python3 - <<'EOF'
      from pathlib import Path…)
  ⎿  28:def _cached_predictions(model, ds, path, device, detector_sha1: str
      = ""):
     82:    cad = float(cfg["roman"]["cadence_min"]) / 1440.0
     … +11 lines (ctrl+o to expand)
  ⎿  Shell cwd was reset to /home/throne/Documents/microlensing/scripts
  ⎿  Updated ~/Documents/microlensing/src/romanlens/eval/report.py +12 -7
      18  from ..dataset import WindowDataset
      19  from ..models.predict import predict_dataset, resolve_device, s
          ummary_features
      20  from ..models.transformer import load_detector
      21 +from ..posterior import file_sha1                              
      22  from .baselines import FEATURE_NAMES, MatchedFilter, feature_ma
          trix
      23  from .metrics import (binned_efficiency, rate_per_million, roc_
          auc, roc_curve, threshold_at_fpr)
      24 
      25  log = logging.getLogger(__name__)
      26 
      27 
      27 -def _cached_predictions(model, ds, path, device):              
      28 +def _cached_predictions(model, ds, path, device, detector_sha1:
         + str = ""):                                                    
      29 +    """Detector outputs on a split, cached; the cache is used o
         +nly for the same detector."""                                  
      30      if path.exists():
      31          z = np.load(path)
      30 -        if len(z["probs"]) == len(ds):                         
      31 -            return {k: z[k] for k in z.files}                  
      32 +        same = "detector_sha1" in z.files and str(z["detector_s
         +ha1"]) == detector_sha1                                        
      33 +        if same and len(z["probs"]) == len(ds):                
      34 +            return {k: z[k] for k in z.files if k != "detector_
         +sha1"}                                                         
      35      pred = predict_dataset(model, ds, batch_size=128, device=de
          vice)
      33 -    np.savez(path, **pred)                                     
      36 +    np.savez(path, **pred, detector_sha1=np.array(detector_sha1
         +))                                                             
      37      return pred
      38 
      39 
     ...
      73      rep.mkdir(parents=True, exist_ok=True)
      74      ev = cfg["evaluation"]
      75      device = resolve_device(str(cfg["train"]["device"]))
      73 -    model, ckpt = load_detector(cfg.path("models") / "detector.
         -pt", device)                                                   
      76 +    det_path = cfg.path("models") / "detector.pt"              
      77 +    model, ckpt = load_detector(det_path, device)              
      78 +    det_sha1 = file_sha1(det_path)                             
      79      root = cfg.path("datasets")
      80      val = WindowDataset(root / "val", in_memory=False)
      81      test = WindowDataset(root / "test", in_memory=False)
      82      cad = float(cfg["roman"]["cadence_min"]) / 1440.0
      78 -    pv = _cached_predictions(model, val, rep / "pred_val.npz", 
         -device)                                                        
      79 -    pt = _cached_predictions(model, test, rep / "pred_test.npz"
         -, device)                                                      
      83 +    pv = _cached_predictions(model, val, rep / "pred_val.npz", 
         +device, det_sha1)                                              
     … +4 lines (ctrl+o to expand)

  Ran 1 shell command (ctrl+o to expand)

● Now the main module, src/romanlens/sets.py:

● Write(~/Documents/microlensing/src/romanlens/sets.py)
  ⎿  Wrote 507 lines to ~/Documents/microlensing/src/romanlens/sets.py
       1 """Named, frozen data sets and the training runs made on them.
       2 
       3 A *set* holds every simulated window one pipeline run needs. It
         is generated once (all of the
       4 CPU-bound simulation) and afterwards only read::
       5 
       6     data/sets/<set_id>/
       7         manifest.json         seed, sizes, timings, the data-def
         ining config, background fingerprint
       8         train/ val/ test/     detector windows (layout in datase
     … +500 lines (~23 KB) (ctrl+o to expand)

● I'll tidy two spots: resuming a set should use the set's own stored config,
  and the resume branches shouldn't rely on an and trick.

● Bash(cd /home/throne/Documents/microlensing && python3 - <<'EOF'
      from pathlib import Path…)
  ⎿  Shell cwd was reset to /home/throne/Documents/microlensing/scripts
  ⎿  Updated ~/Documents/microlensing/src/romanlens/sets.py +9 -2
      143      """Simulate every split of the set that is not on disk yet
           ; mark the set complete."""
      144      c = Config(copy.deepcopy(cfg.to_dict()))
      145      c["seed"] = int(manifest["seed"])
      146 +    for k, v in manifest["config"].items():          # always 
          +simulate with the set's own settings                          
      147 +        if k == "posterior":                                  
      148 +            c["posterior"].update(copy.deepcopy(v))           
      149 +        else:                                                 
      150 +            c[k] = copy.deepcopy(v)                           
      151      for split in ALL_SPLITS:
      152          if (d / split / "info.json").exists():
      153              continue
     ...
      187          if seed is not None and int(seed) != int(m["seed"]):
      188              raise ValueError(f"unfinished set {name!r} has see
           d {m['seed']}, not {seed}")
      189          log.info("resuming unfinished data set %s (seed %d)",
           name, m["seed"])
      185 -        return _fill_set(cfg, set_dir(cfg, name), m, workers) 
          -and set_dir(cfg, name)                                        
      190 +        _fill_set(cfg, set_dir(cfg, name), m, workers)        
      191 +        return set_dir(cfg, name)                             
      192      seed = secrets.randbits(32) if seed is None else int(seed)
      193      set_id = _check_name(name or f"{time.strftime('%Y%m%d-%H%M
           ')}-s{seed}", "set")
      194      d = set_dir(cfg, set_id)
     ...
      218          if m["status"] == "complete":
      219              raise FileExistsError(f"data set {name!r} is alrea
           dy registered and complete")
      220          log.info("resuming registration of %s", name)
      215 -        return _fill_set(cfg, d, m, workers) and d            
      221 +        _fill_set(cfg, d, m, workers)                         
      222 +        return d                                              
      223      if src.is_symlink():
      224          raise ValueError(f"{src} is already a link to {os.read
           link(src)}; it was registered before")
      225      missing = [s for s in DETECTOR_SPLITS if not (src / s / "i
           nfo.json").exists()]

● Now the config keys and the CLI.

● Bash(cd /home/throne/Documents/microlensing && python3 - <<'EOF'
      from pathlib import Path…)
  ⎿  10:  datasets: data/processed/datasets         # simulated train/val/t
     est windows
     13:  sets: data/sets                   # named, frozen data sets (roma
     … +7 lines (ctrl+o to expand)
  ⎿  Shell cwd was reset to /home/throne/Documents/microlensing/scripts
  ⎿  Updated ~/Documents/microlensing/configs/default.yaml +4
      10    datasets: data/processed/datasets         # simulated train/v
          al/test windows
      11    models: models
      12    reports: reports
      13 +  sets: data/sets                   # named, frozen data sets (
         +romanlens dataset --new; see sets.py)                          
      14 +  runs: runs                        # training runs on a set: r
         +uns/<set>/<run>/ (romanlens train --data)                      
      15 
      16  # -------------------------------------------------------------
          --------------
      17  # Real backgrounds: TESS SPOC 2-minute light curves (MAST bulk 
          scripts).
     ...
      126    d_ff: 128
      127    dropout: 0.1                        # heads only (see models
           /transformer.py)
      128    n_classes: 3                        # none / single lens / b
           inary lens
      129 +  attention: auto                     # auto (decomposed softm
          +ax on ROCm GPUs, stock elsewhere) | stock | decomposed        
      130 
      131  train:
      132    device: auto                        # auto | cpu | cuda | mp
           s
      133 +  seed: null                          # weights and batch orde
          +r; null = the data seed                                       
      134    epochs: 16
      135    batch_size: 64
      136    lr: 3.0e-4

● Write(~/Documents/microlensing/src/romanlens/cli.py)  ⎿  Couldn't write file

  Read 1 file (ctrl+o to expand)

∷ Auto mode allowed a read outside the working directories · set 
  permissions.blockReadsOutsideWorkingDirectories to true in settings to
  block such reads

● Write(~/Documents/microlensing/src/romanlens/cli.py)
  ⎿  Added 129 lines, removed 27 lines
       9    evaluate      detection metrics, baselines, posterior calibra
          tion, figures
      10    infer         classify light curves from a file and report po
          steriors, mass, radius
      11    all           backgrounds -> check -> dataset -> train -> pos
          terior -> evaluate
      12 +                                                               
      13 +Named data sets and runs (see sets.py):                        
      14 +  dataset --new [--seed N] [--name ID]   simulate a new frozen 
         +set, incl. posterior simulations                               
      15 +                                         (fresh random seed unl
         +ess --seed; --name resumes one)                                
      16 +  register-set --name ID                 turn the current datas
         +ets folder into a named set                                    
      17 +  sets                                   list data sets and the
         + runs on each                                                  
      18 +  train --data ID [--run NAME]           train on a set; writes
         + runs/<ID>/<NAME>/                                             
      19 +  posterior|evaluate|infer --data ID --run NAME                
      20 +  all --data ID --run NAME               train -> posterior -> 
         +evaluate on a set                                              
      21 +  compare --data ID [--ref NAME]         score every run of a s
         +et on the CPU, side by side                                    
      22  """
      23  from __future__ import annotations
      24 
      25  import argparse
      26  import logging
      27  import sys
      28 +import time                                                    
      29 +import traceback                                               
      30  import warnings
      31 
      32  from .config import load_config
     ...
      45      parser = argparse.ArgumentParser(prog="romanlens", descript
          ion=__doc__,
      46                                       formatter_class=argparse.R
          awDescriptionHelpFormatter)
      47      parser.add_argument("stage", choices=["backgrounds", "check
          ", "dataset", "train", "posterior",
      36 -                                          "evaluate", "infer", 
         -"all"])                                                        
      48 +                                          "evaluate", "infer", 
         +"all", "register-set", "sets", "compare"])                     
      49      parser.add_argument("--config", default=None, help="YAML fi
          le layered over configs/default.yaml")
      50      parser.add_argument("--set", dest="overrides", action="appe
          nd", default=[],
      51                          help="override a config key, e.g. --set
           train.epochs=5")
      52 +    parser.add_argument("--data", help="named data set to work 
         +on (data/sets/<ID>)")                                          
      53 +    parser.add_argument("--run", help="run name within the data
         + set (runs/<ID>/<NAME>)")                                      
      54 +    parser.add_argument("--new", action="store_true", help="dat
         +aset: simulate a new named data set")                          
      55 +    parser.add_argument("--seed", type=int, help="dataset --new
         +: data seed (default: fresh random)")                          
      56 +    parser.add_argument("--name", help="dataset --new / registe
         +r-set: data set ID")                                           
      57 +    parser.add_argument("--ref", help="compare: reference run (
         +default cpu-archive, else the oldest)")                        
      58      parser.add_argument("--input", help="infer: light-curve fil
          e (csv/parquet/OGLE phot.dat)")
      59      parser.add_argument("--output", help="infer: output table p
          ath (csv or parquet)")
      60      parser.add_argument("--format", default="auto", help="infer
          : auto|table|ogle")
     ...
       63      args = parser.parse_args(argv)
       64      _setup_logging(args.verbose)
       65      cfg = load_config(args.config, args.overrides)
       66 +    log = logging.getLogger("romanlens")                      
       67 
       49 -    stages = (["backgrounds", "check", "dataset", "train", "po
          -sterior", "evaluate"]                                         
       50 -              if args.stage == "all" else [args.stage])       
       68 +    from .models.transformer import set_attention_mode        
       69 +    set_attention_mode(str(cfg["model"].get("attention", "auto
          +")))                                                          
       70 +                                                              
       71 +    # --------------------------------------------------------
          +---- set management                                           
       72 +    if args.stage == "sets":                                  
       73 +        from .sets import print_sets                          
       74 +        print_sets(cfg)                                       
       75 +        return 0                                              
       76 +    if args.stage == "register-set":                          
       77 +        if not args.name:                                     
       78 +            parser.error("register-set needs --name")         
       79 +        from .sets import register_set                        
       80 +        register_set(cfg, args.name)                          
       81 +        return 0                                              
       82 +    if args.stage == "compare":                               
       83 +        if not args.data:                                     
       84 +            parser.error("compare needs --data")              
       85 +        from .sets import compare_runs                        
       86 +        compare_runs(cfg, args.data, args.ref)                
       87 +        return 0                                              
       88 +    if args.stage == "dataset" and args.new:                  
       89 +        from .sets import create_set                          
       90 +        d = create_set(cfg, seed=args.seed, name=args.name)   
       91 +        print(f"data set ready: {d.name}  (train on it with: r
          +omanlens train --data {d.name})")                             
       92 +        return 0                                              
       93 +    if args.new or args.seed is not None:                     
       94 +        parser.error("--new / --seed only go with the dataset 
          +stage")                                                       
       95 +                                                              
       96 +    # --------------------------------------------------------
          +---- stages                                                   
       97 +    run = None                                                
       98 +    if args.data:                                             
       99 +        if args.stage in ("backgrounds", "check", "dataset"): 
      100 +            parser.error(f"{args.stage} does not take --data (
          +sets are made with `dataset --new`)")                         
      101 +        from .models.predict import resolve_device            
      102 +        from .sets import apply_set                           
      103 +        run = args.run                                        
      104 +        if run is None:                                       
      105 +            if args.stage not in ("train", "all"):            
      106 +                parser.error(f"{args.stage} --data needs --run
          + NAME (see `romanlens sets`)")                                
      107 +            dev = resolve_device(str(cfg["train"]["device"])) 
      108 +            run = f"{time.strftime('%Y%m%d-%H%M')}-{'gpu' if d
          +ev.type == 'cuda' else dev.type}"                             
      109 +            log.info("run name: %s", run)                     
      110 +        cfg = apply_set(cfg, args.data, run)                  
      111 +    elif args.run:                                            
      112 +        parser.error("--run needs --data")                    
      113 +                                                              
      114 +    if args.stage == "all":                                   
      115 +        stages = (["train", "posterior", "evaluate"] if args.d
          +ata                                                           
      116 +                  else ["backgrounds", "check", "dataset", "tr
          +ain", "posterior", "evaluate"])                               
      117 +    else:                                                     
      118 +        stages = [args.stage]                                 
      119      for stage in stages:
       52 -        logging.getLogger("romanlens").info("=== stage: %s ===
          -", stage)                                                     
       53 -        if stage == "backgrounds":                            
       54 -            from .io.tess import build_backgrounds            
       55 -            build_backgrounds(cfg)                            
       56 -        elif stage == "check":                                
       57 -            from .eval.recovery import run_injection_check    
       58 -            run_injection_check(cfg)                          
       59 -        elif stage == "dataset":                              
       60 -            from .dataset import build_datasets               
       61 -            build_datasets(cfg)                               
       62 -        elif stage == "train":                                
       63 -            from .train import train_detector                 
       64 -            train_detector(cfg)                               
       65 -        elif stage == "posterior":                            
       66 -            from .posterior import train_posterior            
       67 -            train_posterior(cfg)                              
       68 -        elif stage == "evaluate":                             
       69 -            from .eval.report import run_evaluation           
       70 -            run_evaluation(cfg)                               
       71 -        elif stage == "infer":                                
       72 -            if not args.input:                                
       73 -                parser.error("infer needs --input")           
       74 -            from .infer import run_inference                  
       75 -            run_inference(cfg, args.input, args.output, fmt=ar
          -gs.format, season=args.season)                                
      120 +        log.info("=== stage: %s ===", stage)                  
      121 +        t0 = time.time()                                      
      122 +        try:                                                  
      123 +            _run_stage(stage, cfg, args, parser, run)         
      124 +        except BaseException as exc:                          
      125 +            if args.data and stage in ("train", "posterior", "
          +evaluate"):                                                   
      126 +                from .sets import run_dir, update_run         
      127 +                if (run_dir(cfg, args.data, run) / "run.json")
          +.exists():                                                    
      128 +                    update_run(cfg, args.data, run, status=f"{
          +stage} failed",                                               
      129 +                               error=f"{type(exc).__name__}: {
          +exc}", traceback=traceback.format_exc(limit=8))               
      130 +            raise                                             
      131 +        log.info("=== stage %s done in %.0fs ===", stage, time
          +.time() - t0)                                                 
      132      return 0
      133 
      134 
      135 +def _run_stage(stage: str, cfg, args, parser, run: str | None)
          + -> None:                                                     
      136 +    if stage == "backgrounds":                                
      137 +        from .io.tess import build_backgrounds                
      138 +        build_backgrounds(cfg)                                
      139 +    elif stage == "check":                                    
      140 +        from .eval.recovery import run_injection_check        
      141 +        run_injection_check(cfg)                              
      142 +    elif stage == "dataset":                                  
      143 +        from .dataset import build_datasets                   
      144 +        build_datasets(cfg)                                   
      145 +    elif stage == "train":                                    
      146 +        from .train import train_detector                     
      147 +        if args.data:                                         
      148 +            from .models.predict import resolve_device        
      149 +            from .sets import start_run, training_summary, upd
          +ate_run                                                       
      150 +            start_run(cfg, args.data, run, resolve_device(str(
          +cfg["train"]["device"])))                                     
      151 +            ckpt = train_detector(cfg)                        
      152 +            update_run(cfg, args.data, run, status="trained", 
          +training=training_summary(ckpt))                              
      153 +        else:                                                 
      154 +            train_detector(cfg)                               
      155 +    elif stage == "posterior":                                
      156 +        from .posterior import train_posterior                
      157 +        t0 = time.time()                                      
      158 +        train_posterior(cfg)                                  
      159 +        if args.data:                                         
      160 +            from .sets import read_json, update_run           
      161 +            cal = cfg.path("reports") / "calibration.json"    
      162 +            update_run(cfg, args.data, run, status="posterior 
          +done",                                                        
      163 +                       posterior={"seconds": round(time.time()
          + - t0, 1),                                                    
      164 +                                  "calibration": read_json(cal
          +) if cal.exists() else None})                                 
      165 +    elif stage == "evaluate":                                 
      166 +        from .eval.report import run_evaluation               
      167 +        res = run_evaluation(cfg)                             
      168 +        if args.data:                                         
      169 +            from .sets import update_run                      
      170 +            det = res["detector"]                             
      171 +            update_run(cfg, args.data, run, status="evaluated"
          +,                                                             
      172 +                       evaluation={"seconds": round(res["eval_
          +seconds"], 1), "test_auc": det["auc"],                        
      173 +                                   "tpr_at_fpr": {k: v["tpr"] 
          +for k, v in det["at_fpr"].items()}})                          
      174 +    elif stage == "infer":                                    
      175 +        if not args.input:                                    
      176 +            parser.error("infer needs --input")               
      177 +        from .infer import run_inference                      
      178 +        run_inference(cfg, args.input, args.output, fmt=args.f
          +ormat, season=args.season)                                    
      179 +                                                              
      180 +                                                              
      181  if __name__ == "__main__":
      182      sys.exit(main())

● A failed train on an existing run name would mark that finished run as failed,
  so the error handler needs to skip that case.

● Update(~/Documents/microlensing/src/romanlens/cli.py)
  ⎿  Added 2 lines, removed 1 line
      122          try:
      123              _run_stage(stage, cfg, args, parser, run)
      124          except BaseException as exc:
      125 -            if args.data and stage in ("train", "posterior", "
          -evaluate"):                                                   
      125 +            # FileExistsError: refused to overwrite an existin
          +g run, which must stay as it is                               
      126 +            if args.data and stage in ("train", "posterior", "
          +evaluate") and not isinstance(exc, FileExistsError):          
      127                  from .sets import run_dir, update_run
      128                  if (run_dir(cfg, args.data, run) / "run.json")
           .exists():
      129                      update_run(cfg, args.data, run, status=f"{
           stage} failed",

  Ran 2 shell commands (ctrl+o to expand)

● All 37 existing tests pass, so I'm starting an end-to-end trial on a small
  dataset in the scratchpad before touching your real data. · summary

  Ran 1 shell command (ctrl+o to expand)

● The register, write guard, and fresh-seed sets are working. Next I'll check
  that the stored posterior simulations match the old in-line path and that a
  new set holds different data. · summary

  Ran 1 shell command (ctrl+o to expand)

● Both checks pass. Next, two tiny training runs on the same set, one on CPU and
  one on GPU, then the posterior, evaluation and comparison.

  Ran 1 shell command (ctrl+o to expand)

● The full flow works: stored simulations now encode in under a second, and the
  manifest records the GPU, CWSR state and attention path. Last, I'll confirm
  that model.attention=stock switches the GPU back to the unpatched kernel. 
  · summary

  Ran 1 shell command (ctrl+o to expand)

● The GPU test with stock attention hit one non-finite step out of about 38,
  which the new guard skipped, while the patched run had none, so the fault is
  real during training. I'm now registering the real data as v11-base and
  simulating the 62,000 posterior windows in the background. · summary

  Ran 3 shell commands (ctrl+o to expand)

● Data moved and linked; the posterior simulations are running. Meanwhile I'll
  attach the archived CPU detector as the reference run cpu-archive.

  Ran 1 shell command (ctrl+o to expand)

● While that runs, I'll document the new commands. First I'll find where the
  README covers usage.

  Read 1 file, ran 2 shell commands (ctrl+o to expand)

● Update(~/Documents/microlensing/docs/PIPELINE.md)
  ⎿  Added 35 lines
      50  seeded per example (`seed`, split, index), so any dataset can b
          e regenerated
      51  exactly.
      52 
      53 +### Named data sets and runs (`sets.py`)                       
      54 +                                                               
      55 +All simulation is CPU work. A *data set* does it once and is th
         +en read-only, so                                               
      56 +training runs (CPU, GPU, different GPU settings, different trai
         +ning seeds) can be                                             
      57 +compared on exactly the same windows:                          
      58 +                                                               
      59 +```bash                                                        
      60 +romanlens dataset --new                 # fresh random seed eve
         +ry time -> data/sets/<id>/ (~4.5 GB)                           
      61 +romanlens dataset --new --seed 123      # recreate a set exactl
         +y; --name ID names it (and resumes it)                         
      62 +romanlens sets                          # list sets and the run
         +s on each                                                      
      63 +romanlens train --data ID --run gpu-a   # -> runs/ID/gpu-a/{run
         +.json,models,reports,sbi}                                      
      64 +romanlens all --data ID --run gpu-a     # train -> posterior ->
         + evaluate                                                      
      65 +romanlens compare --data ID             # every run of the set 
         +scored on the CPU, side by side                                
      66 +```                                                            
      67 +                                                               
      68 +- A set holds train / val / test **and** the 62k posterior simu
         +lations as stored                                              
      69 +  light curves. The posterior stage only encodes them with the 
         +run's detector                                                 
      70 +  (seconds on a GPU) instead of simulating them again for every
         + detector (~28 min).                                           
      71 +- Background stars keep their fixed train / test split, so a ne
         +w set never puts                                               
      72 +  test stars into training.                                    
      73 +- A run on a set always uses the set's data settings (`roman`, 
         +`simulation`,                                                  
      74 +  `priors`, `impostors`, `tess`, posterior prior) and its seed;
         + `train.seed` sets                                             
      75 +  the initial weights and batch order (default: the data seed).
      76 +- `run.json` records the device, torch / HIP versions, `amdgpu 
         +cwsr_enable`, GPU                                              
      77 +  environment variables, the attention path, skipped non-finite
         + steps, timings and                                            
      78 +  metrics. A failed stage is recorded there too.               
      79 +- `model.attention`: `auto` (step-by-step softmax on ROCm GPUs,
         + see                                                           
      80 +  `models/transformer.py`), `stock` (torch's fused kernel, for 
         +fault experiments) or                                          
      81 +  `decomposed`.                                                
      82 +- To judge whether a GPU run is accurate enough, compare it wit
         +h the spread of two                                            
      83 +  or three CPU runs that differ only in `train.seed`.          
      84 +- `v11-base` is the v1.1 data registered as a set (seed 2026121
         +2);                                                            
      85 +  `data/processed/datasets` links to it, so commands without `-
         +-data` read the same                                           
      86 +  files. `cpu-archive` on it is the CPU-trained v1.1 detector. 
      87 +                                                               
      88  ## Data: why TESS, and how it becomes Roman-like
      89 
      90  RMDC26 was ruled out because every curve contains an event (no
          controls, no

● Next I'll update the project memory so later sessions know where the data now
  lives.

  Ran 1 shell command, recalled 1 memory, wrote 1 memory (ctrl+o to expand)

● It's simulating at about 194 windows per second, five times faster than the
  old in-line path at 37 per second. That's because the main process no longer
  runs the detector between batches. It should finish in about 5 minutes.

✻ Baked for 10m 36s · done 8:12 PM

● Background command "Register current datasets as set v11-base and simulate
  posterior windows" completed (exit code 0)

  Ran 1 shell command (ctrl+o to expand)

● The set is complete. I'll run compare once on the real set. That checks it
  works at full size, and it saves the reference run's CPU predictions so later
  comparisons start faster.

  Ran 1 shell command (ctrl+o to expand)

● The system is built, and your current data is registered as the set v11-base.
  Your archived CPU detector is attached to it as the reference run cpu-archive.
  The 37 existing tests pass, and a full trial on a tiny set worked end to end.
  Nothing is committed.

  What's on disk now
  - data/sets/v11-base/ (4.5 GB): your existing train/val/test (seed 20261212),
    moved there, plus the 62,000 posterior simulations as stored light curves.
  - data/processed/datasets is now a link to that set, so
    data/archive/full_gpu.sh and every command without --data read the same
    files as before.
  - The posterior simulations took 4.7 minutes, against about 28 minutes in the
    old in-line path. They are only done once per set; each new detector just
    reads them in a few seconds.
  - I checked the stored simulations against the old path: they are the same
    light curves and parameters, bit for bit. A set made with --new really does
    contain different data.

  Commands
  romanlens dataset --new                        # fresh random seed each time 
  (~10 min, 4.5 GB)
  romanlens dataset --new --seed 123             # recreate a set exactly
  romanlens sets                                 # list sets and their runs
  romanlens all --data v11-base --run gpu-a      # train -> posterior -> 
  evaluate
  romanlens train --data v11-base --run gpu-stock --set model.attention=stock
  # unpatched GPU attention
  romanlens compare --data v11-base              # all runs scored on the CPU, 
  side by side

  Each run's run.json records the GPU model, torch and HIP versions, the CWSR
  setting, GPU environment variables, which attention was used, skipped steps
  and timings. A failed stage is recorded there too.

  Reference numbers (cpu-archive, scored on the test windows)
  - AUC 0.9922.
  - True-positive rate 0.870 at 1% false positives.
  - Sampling noise on that rate is about ±0.005, so differences between runs
    smaller than that mean nothing.

  A GPU finding from the trial runs

  On the tiny trial set, a 2-epoch GPU run with stock attention hit 1 NaN step
  in about 38, and the new guard skipped it. The same run with the patched
  attention had 0. So the fault still shows up in real training, even though the
  standalone softmax test found none today. Training is a better way to
  reproduce it than the diagnostic script.

  Other changes along the way
  - dataset.py: a guard so a finished set can't be simulated over.
  - train.py: a train.seed option, separate from the data seed.
  - model.attention config key: auto, stock or decomposed.
  - Two cache fixes: the posterior stage and the evaluation stage now reuse
    saved results only if the same detector made them. Before, they could
    quietly reuse an old detector's output.
  - docs/PIPELINE.md: a new section documenting the commands above.

  A full GPU training run on v11-base with the patched attention takes romanlens
  all --data v11-base --run gpu-patched. You'd then compare it with
  cpu-archive. For a fair "accurate enough" test, also train one more CPU run
  with --set train.seed=2. That takes about 85 minutes and shows how much two
  CPU runs normally differ.

  Should I start the patched GPU training run on v11-base now?

✻ Cooked for 2m 22s · done 8:18 PM

❯ yes, start the patched GPU run                                                

  Ran 1 shell command (ctrl+o to expand)

● I'll check that the run started on the GPU and estimate how long an epoch
  takes.

  Ran 1 shell command (ctrl+o to expand)

● The patched GPU run is going. It's running on the RX 5700 XT with the patched
  attention (CWSR on, 6 CPU threads) and is in epoch 1 with no skipped steps.

  - Speed: 4.4 training steps per second, against 1.6 on the CPU, about 2.75×
    faster. An epoch should take about 2 minutes instead of 5.7.
  - Timing: training stops at 16 epochs at most, or earlier if validation loss
    stops improving. That's about 30 minutes, then the posterior and evaluation
    stages.
  - Where it writes: the log is logs/v11-base_gpu-patched.log and results go to
    runs/v11-base/gpu-patched/.

  When it finishes, I'll run romanlens compare --data v11-base and report the
  GPU run against cpu-archive. That covers AUC, true-positive rate at 1% and
  0.1% false positives, skipped steps, and how often the two detectors make
  different calls on the same test windows.
✻ Worked for 35s · done 8:23 PM

● Background command "Train, posterior and evaluate a patched GPU run on
  v11-base" completed (exit code 0)

  Ran 1 shell command (ctrl+o to expand)

● Training finished with no errors. Next I'll compare the GPU run against the
  CPU reference.

  Ran 2 shell commands, wrote 1 memory (ctrl+o to expand)

● The patched GPU run finished training, posterior and evaluation with no NaN
  faults. Its accuracy matches or beats the CPU detector on every measure, and
  training was 3.4× faster.

  ┌────────────────────────────────────┬─────────────────┬─────────────────┐
  │                                    │      CPU        │      GPU        │
  │                                    │  (cpu-archive)  │  (gpu-patched)  │
  ├────────────────────────────────────┼─────────────────┼─────────────────┤
  │ Skipped (NaN) steps                │ 0               │ 0 out of 7,020  │
  ├────────────────────────────────────┼─────────────────┼─────────────────┤
  │ Time per epoch                     │ 341 s           │ 100 s           │
  ├────────────────────────────────────┼─────────────────┼─────────────────┤
  │ Best epoch / epochs run            │ 11 / 15         │ 11 / 15         │
  ├────────────────────────────────────┼─────────────────┼─────────────────┤
  │ Validation loss                    │ 0.3630          │ 0.3610          │
  ├────────────────────────────────────┼─────────────────┼─────────────────┤
  │ Test AUC                           │ 0.9922          │ 0.9927          │
  ├────────────────────────────────────┼─────────────────┼─────────────────┤
  │ True-positive rate at 1% false     │ 0.870           │ 0.899           │
  │ positives                          │                 │                 │
  ├────────────────────────────────────┼─────────────────┼─────────────────┤
  │ True-positive rate at 0.1% false   │ 0.659           │ 0.694           │
  │ positives                          │                 │                 │
  └────────────────────────────────────┴─────────────────┴─────────────────┘

  What this shows
  - The patch holds up in real training. There were no NaN steps over 15 full
    epochs with CWSR on and the desktop running normally. In the earlier trial,
    the stock attention hit one in only about 38 steps.
  - The GPU detector is at least as good. Some of its lead in true-positive rate
    comes from its threshold, which is set on the validation windows. On the
    test windows that threshold let through slightly more false positives (0.90%
    vs 0.68%), so the real gap is smaller than 0.870 vs 0.899 suggests. Nothing
    points to the GPU being worse.
  - The two detectors disagree on 3.1% of test windows at the 1% threshold. The
    average difference in lensing probability is 0.025. Some disagreement is
    expected, because the GPU does the arithmetic in a different order and
    training drifts apart. I can't yet say whether 3.1% is normal. That needs a
    second CPU run with a different training seed (--set train.seed=2, about 85
    minutes) to see how much two CPU runs differ from each other.
  - The posterior looks well calibrated. The 95% intervals contain the true
    value 92–93% of the time, close to v1.0's 92–95% on the CPU. The 90%
    intervals cover 87%.

  Where the time goes now

  ┌───────────┬───────┬─────────────────────────────────────────────────────┐
  │   Stage   │ Time  │                        Note                         │
  ├───────────┼───────┼─────────────────────────────────────────────────────┤
  │ Train     │ 25    │ was 85 min on CPU                                   │
  │           │ min   │                                                     │
  ├───────────┼───────┼─────────────────────────────────────────────────────┤
  │           │ 25.5  │ encoding the stored simulations took 40 s, against  │
  │ Posterior │ min   │ about 28 min of simulating before; training the     │
  │           │       │ posterior network took 21 min                       │
  ├───────────┼───────┼─────────────────────────────────────────────────────┤
  │ Evaluate  │ 7.6   │                                                     │
  │           │ min   │                                                     │
  └───────────┴───────┴─────────────────────────────────────────────────────┘

  The posterior network is hard-coded to the CPU in posterior.py, so it's now
  the slowest stage.

  Results are in runs/v11-base/gpu-patched/, and the comparison table is in
  runs/v11-base/comparison.md. Nothing is committed.

  Should I start the second CPU run (--set train.seed=2, about 85 minutes) to
  see whether 3.1% disagreement is normal between runs?

✻ Crunched for 2m 30s · done 9:23 PM

❯ So if this were to analyze real images from roman, after the model was fully  
  trained, each dataset would take 7.6 mins? And each dataset is multiple       
  brightness values per patch of sky per timestep? So in theory this could      
  detect lensing far faster than roman could capture images?                    

● The short answer is no on the first two points and "yes, but" on the third.
  Before answering I'll measure the GPU's real throughput and pull the
  false-positive numbers from the evaluation.

  Ran 1 shell command (ctrl+o to expand)

● No to the first two, and "yes, but" to the third. The real limit isn't speed,
  it's false alarms.

  1. The 7.6 minutes isn't the cost of analyzing new data.

  The evaluate stage grades the model. It runs the detector on 15,000 held-out
  windows and fits the comparison methods (matched filter, random forest) on
  3,000 light curves. It also draws posteriors and makes figures, and the
  comparison methods take most of the time. Running the trained detector on new
  data (romanlens infer) is much cheaper. I just measured it on the GPU at
  10,000 windows in 5.3 s, about 1,900 windows per second.

  2. The model doesn't look at images.

  Its input is a light curve: one star's brightness over time. A "window" is one
  star over one 70.5-day season, measured every 12.1 minutes, which is 8,416
  brightness values plus their error bars. That's one value per star per
  exposure, not a patch of sky per time step.

  Turning Roman's images into light curves (measuring each star's brightness in
  every exposure) is a separate, heavy processing step done before this model.
  It isn't part of this project.

  3. Faster than Roman collects data? In throughput, yes, by a wide margin.

  The survey watches roughly 100 million stars (order of magnitude). At 1,900
  windows per second, scoring a whole season takes about 15 hours on your one RX
  5700 XT, against 70.5 days to collect it. That's about 100× headroom. Two
  caveats:

  - It can't detect anything sooner. The model classifies a finished season
    window. It was trained on windows that are at least 60% complete, so it
    can't flag an event while it's still unfolding unless it's retrained and
    tested on partial windows.
  - False alarms are the real limit. Real lensing is rare: about 1 star in
    100,000 per season. Over 100 million stars that's about 1,000 events,
    against 99.999 million non-events. From the GPU run's evaluation:

  ┌──────────────────┬──────────┬───────────────────┬──────────────────────┐
  │ False-positive   │ Events   │ False alarms per  │  Share of flagged    │
  │       rate       │  found   │    100M stars     │  windows that are    │
  │                  │          │                   │         real         │
  ├──────────────────┼──────────┼───────────────────┼──────────────────────┤
  │ 1%               │ 90%      │ ~1,000,000        │ 0.1%                 │
  ├──────────────────┼──────────┼───────────────────┼──────────────────────┤
  │ 0.1%             │ 69%      │ ~100,000          │ 0.5%                 │
  ├──────────────────┼──────────┼───────────────────┼──────────────────────┤
  │ 0.01%            │ 59%      │ ~10,000           │ 2.9%                 │
  └──────────────────┴──────────┴───────────────────┴──────────────────────┘

  Even at the strictest setting, about 97% of flagged windows would be false
  alarms. Also, the test split has only 5,005 non-lensing windows, so
  false-positive rates below about 1 in 10,000 can't be measured with it at all.
  Scaling to real Roman data would need false-positive rates near one in a
  million. That means far more non-lensing test windows to measure them, and
  probably a second-stage check on flagged candidates.

  The model is also trained on simulated Roman-like light curves built from TESS
  stars. Its performance on real Roman data would have to be checked once that
  data exists.

✻ Brewed for 43s · done 9:33 PM

❯ When training our model, is the mechanism that tells it whether it scored     
  correctly or not, in place? Does the model get feedback when it classifies    
  something right vs something wrong? Also, you said that 97% of our flagged    
  windows are false alarms, and the one in a million figure for roman seems     
  daunting, would it ever be possible to achieve this level of accuracy with    
  this kind of solution? Is this something fixed by adding more non-lensing     
  windows, or lens flares/other kinds of noise, or a new solution altogether?   

● I'll check two things before answering: which kinds of non-lensing windows the
  detector is mistaking for lensing, and what the roadmap already plans.

  Ran 3 shell commands (ctrl+o to expand)

● 1. Yes, the model gets feedback on every training example.

  Every training window has a known answer, because the simulator made it. The
  simulator knows whether it injected nothing, a single lens or a binary lens,
  and with which parameters. Training works like this:

  - The model outputs probabilities for the three classes on a batch of 64
    windows.
  - The penalty is graded, not just right/wrong. It is the cross-entropy: minus
    the log of the probability given to the correct class.
    - Confident and right (p = 0.99): penalty 0.01.
    - Unsure (p = 0.5): penalty 0.69.
    - Confident and wrong (p = 0.01): penalty 4.6.
    - Classes are weighted so the rarer ones count fairly.
  - A second penalty applies to lensing windows. A separate part of the model
    must also estimate the event's parameters (timescale, impact parameter, and
    so on), and is penalized for misses.
  - Backpropagation then adjusts all 198,577 weights slightly to reduce those
    penalties. That happens 468 times per epoch.
  - After each epoch, it's scored on 5,000 validation windows it never trains 
    on. The best version is kept, and training stops after 4 epochs without
    improvement. That's why the GPU run kept epoch 11 and stopped at 15.

  One gap: the penalty rewards being right on the training mix, which is half
  lensing. Nothing pushes specifically on the rare 1-in-10,000 mistakes that
  matter at survey scale. The config has a train.hard_negative_weight setting
  meant for that, but I checked and no code uses it, so it does nothing right
  now.

  2. Can it reach one in a million?

  Here's what the false alarms actually are, from the GPU run:

  ┌───────────┬─────────────┬────────┬──────────┬───────────┬──────────────┐
  │ Threshold │  Outbursts  │ Flares │ Glitches │  Plain    │  Variable    │
  │           │             │        │          │   stars   │    stars     │
  ├───────────┼─────────────┼────────┼──────────┼───────────┼──────────────┤
  │ 1%        │ 6.2%        │ 0.5%   │ 0.3%     │ 0.05%     │ 0            │
  │           │ flagged     │        │          │           │              │
  ├───────────┼─────────────┼────────┼──────────┼───────────┼──────────────┤
  │ 0.1%      │ 1.2%        │ 0      │ 0        │ 0         │ 0            │
  ├───────────┼─────────────┼────────┼──────────┼───────────┼──────────────┤
  │ 0.01%     │ 0.17%       │ 0      │ 0        │ 0         │ 0            │
  └───────────┴─────────────┴────────┴──────────┴───────────┴──────────────┘

  At the strict thresholds, every false alarm is an outburst (a dwarf-nova-like
  event: fast rise, slow decay). The strict thresholds also cost the short
  events most:
  - Free-floating planets: 75% detected at 1%, 8% at 0.1%, 1% at 0.01%.
  - Nearby lenses: 52% at 1%, then almost none at stricter thresholds.

  Taking your three options in turn:

  - More non-lensing windows: needed for measuring, but they won't fix the 
    problem.
    - The test set has 5,005 non-lensing windows. At the 0.01% threshold there
      was 1 false alarm, so the true rate could be up to about 1 in 1,000 (95%
      limit). Showing one in a million with zero false alarms takes about 3
      million control windows.
    - Those windows have to come from many different real stars. The current
      background bank has only 2,000 TESS stars, so millions of windows would
      reuse the same few hundred test stars. The roadmap's source for more is
      the roughly 21,000 eligible TESS stars, plus Gaia DR4.
    - More plain stars won't improve the detector, because they already almost
      never fool it.
  - More kinds of impostors: helps, if aimed at what fools it. Stellar flares
    are already in and rarely fool it at strict thresholds (none at 0.1% or
    0.01%). Outbursts are the problem.
    - The current outbursts are synthetic shapes. Real templates would teach the
      detector what it actually faces: OGLE dwarf novae and young-star
      bursters. So would adding eclipsing binaries.
    - The limit: the detector only learns to reject what you simulate. Real
      Roman data will contain things nobody simulated, so this alone can't
      promise one in a million.
  - A new solution: not a replacement, but extra stages that add new 
    information. This is where the big gains come from, and it's how working
    microlensing surveys get clean event lists: an automatic search, then model
    fits, then human checks. Independent checks multiply: a detector at 1 in
    10,000 followed by a check that passes only 1% of impostors gives 1 in a
    million. "Independent" means using information the detector doesn't have:
    - Colour: lensing brightens all wavelengths by the same factor, and
      outbursts don't. Roman takes a second filter roughly every 12 hours, which
      attacks the main false-alarm class directly.
    - Repetition: a star is essentially never lensed twice, while dwarf novae
      burst again within weeks to months. Roman's six seasons catch them.
    - Shape fits: fit a lensing model and an outburst model to each flagged
      window and compare. A simple lensing event is symmetric; an outburst rises
      fast and decays slowly.
    - Neighbouring stars: one real event can leak into nearby stars' light
      curves.

  So yes, it's realistic as a pipeline: this detector as the fast first stage
  (about 15 hours per season on your GPU), then colour, repeat and fit checks on
  the few thousand survivors. These are the top items already in
  docs/ROADMAP.md (sections 1 and 3). The hardest case is the shortest events. A
  free-floating planet lasting a few hours, seen in one filter, can look like a
  flare or outburst. For those, colour is probably the only way to reach high
  purity without losing most of them.

  The cheapest experiment now is to wire up hard_negative_weight so outbursts
  count more in the penalty, then train a GPU run on v11-base (about 25 minutes)
  and compare it with gpu-patched.

✻ Sautéed for 1m 9s · done 9:43 PM