# Fine-tune U-Net Spleeter (train.py) trên GPU Colab, rồi chấm bằng evaluate.py, lưu mọi thứ lên Google Drive.
# Cần: `colab` đã cài và đăng nhập (uv tool install google-colab-cli).
#
# Trên Drive (mặc định MyDrive/DSP-Final):
#   checkpoints/  Spleeter .pt, BS-RoFormer .ckpt/.yaml (tải/chuyển một lần, lần sau dùng lại)
#                 spleeter_finetune_<thời gian>.pt và .json (số liệu train)
#   results/      train_<thời gian>.log, eval_<thời gian>/ (matrix.csv, phase.csv, WAV)
# Bản sao nhỏ (log, json, csv) được tải về results\colab_train_<thời gian> trên máy.
#
# Ví dụ:
#   .\colab_train.ps1                       # 100 bước, 8 bài train, chấm trên validation
#   .\colab_train.ps1 -Steps 300 -KeepSession
#   .\colab_train.ps1 -Crowd -Steps 500 -Tracks 40 -Lr 5e-5   # train có trộn tiếng khán giả
#
# Với -Crowd: tải một nhóm bản thu split train của CrowdioSet (chỉ CC0/CC-BY, 10–60 giây),
# bỏ hai bản Freesound 199277 và 365132 đang dùng cho validation/test. Nguồn và giấy phép
# từng file được ghi vào results/crowd_sources_<thời gian>.csv trên Drive.
#
#   .\colab_train.ps1 -UseCheckpoint spleeter_finetune_crowd_20261219_164607.pt -Prefilter
# Không train; chấm checkpoint có sẵn, thêm lọc khán giả trước khi tách. Mẫu "khác" là
# CrowdioSet train/events/0000054_Initial_Applause.wav (CC0, unfa), không nằm trong 24 bản
# thu dùng để train và không phải bản thu của validation/test.

param(
    [int]$Steps = 100,
    [int]$Tracks = 8,
    [int]$BatchSize = 4,
    [double]$Lr = 1e-5,
    [ValidateSet("validation", "test")][string]$Split = "validation",
    [switch]$Crowd,                         # trộn tiếng khán giả CrowdioSet khi train
    [int]$CrowdCount = 24,                  # số bản thu khán giả lấy từ split train của CrowdioSet
    [string]$UseCheckpoint,                 # tên file .pt có sẵn trong checkpoints/ trên Drive: bỏ qua train, chỉ chấm
    [switch]$Prefilter,                     # chấm thêm lọc khán giả trước khi tách (oracle, Wiener, NMF)
    [string]$DriveDir = "/content/drive/MyDrive/DSP-Final",
    [string]$Gpu = "T4",
    [string]$Session = "train",
    [switch]$KeepSession
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:MSYS_NO_PATHCONV = "1"

$Root = $PSScriptRoot
$Remote = "/content/proj"
$BsName = "model_bs_roformer_ep_317_sdr_12.9755"
$BsCkptUrl = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/$BsName.ckpt"
$BsCfgUrl = "https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/$BsName.yaml"
$MusdbUrl = "https://zenodo.org/records/3270814/files/MUSDB18-7-WAV.zip?download=1"
$Backend = "459c765e8f3d52640d1b5bc5d96ebdbe94ab0762"
$CrowdFiles = "199277__kentvideoproduction__applause.wav", "365132__soundsexciting__crowd-cheering.wav"

function Run-Colab {
    & colab @args
    if ($LASTEXITCODE -ne 0) { throw "colab $($args -join ' ') lỗi (mã $LASTEXITCODE)" }
}

function Exec-Remote([string]$Code, [int]$Timeout = 600, [int]$Retries = 0) {
    # colab exec chỉ nhận file, nên ghi code ra file tạm (UTF-8 không BOM) rồi chạy.
    $tmp = Join-Path $env:TEMP "colab_train_step.py"
    [IO.File]::WriteAllText($tmp, $Code, (New-Object Text.UTF8Encoding($false)))
    for ($try = 0; $true; $try++) {
        & colab exec -s $Session -f $tmp --timeout $Timeout
        if ($LASTEXITCODE -eq 0) { return }
        if ($try -ge $Retries) { throw "colab exec lỗi (mã $LASTEXITCODE)" }
        Write-Host ">> Lỗi, thử lại ($($try + 1)/$Retries)..."
        Start-Sleep -Seconds 10
    }
}

if (-not (Get-Command colab -ErrorAction SilentlyContinue)) {
    throw "Không tìm thấy lệnh colab. Cài bằng: uv tool install google-colab-cli"
}
foreach ($f in $CrowdFiles) {
    if (-not (Test-Path (Join-Path $Root "data/crowd/$f"))) { throw "Thiếu data/crowd/$f" }
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Tag = if ($Crowd) { "crowd_$stamp" } else { $stamp }
if ($Prefilter) { $Tag = "prefilter_$Tag" }
$Finetuned = if ($UseCheckpoint) { "$DriveDir/checkpoints/$UseCheckpoint" } else { "$DriveDir/checkpoints/spleeter_finetune_$Tag.pt" }
$TrainLog = "$DriveDir/results/train_$Tag.log"
$EvalDir = "$DriveDir/results/eval_$Tag"
$CrowdSources = "$DriveDir/results/crowd_sources_$Tag.csv"
$LocalOut = Join-Path $Root "results/colab_train_$Tag"

try {
    # 1. Session GPU.
    $sessions = (& colab sessions 2>&1) -join "`n"
    if ($sessions -notmatch "\b$Session\b") {
        Write-Host ">> Tạo session $Session ($Gpu)..."
        Run-Colab new -s $Session --gpu $Gpu
    } else {
        Write-Host ">> Dùng lại session $Session"
    }

    # 2. Mount Drive nếu chưa mount. Lần đầu mỗi session cần cấp quyền trên trình duyệt rồi nhấn Enter.
    # Kiểm tra bằng ismount: nếu mount hỏng, ghi vào /content/drive chỉ tạo thư mục trên VM.
    # colab drivemount có thể trả mã 0 dù mount lỗi, nên kiểm tra lại sau mỗi lần thử.
    $tmp = Join-Path $env:TEMP "colab_train_check.py"
    [IO.File]::WriteAllText($tmp, "import os; print('MOUNTED' if os.path.ismount('/content/drive') else 'NO')",
                            (New-Object Text.UTF8Encoding($false)))
    for ($try = 1; ((& colab exec -s $Session -f $tmp 2>&1) -join "`n") -notmatch "MOUNTED"; $try++) {
        if ($try -gt 3) { throw "Không mount được Google Drive sau 3 lần thử" }
        Write-Host ">> Mount Google Drive, lần $try (đợi trang Google báo xong, chọn đúng tài khoản, rồi mới nhấn Enter)..."
        & colab drivemount -s $Session
    }
    Write-Host ">> Đã mount Google Drive"

    # 3. Source code và file khán giả.
    Exec-Remote "import os; os.makedirs('$Remote/data/crowd', exist_ok=True); os.makedirs('$DriveDir/checkpoints', exist_ok=True); os.makedirs('$DriveDir/results', exist_ok=True)" 60
    foreach ($f in "audio.py", "model.py", "train.py", "evaluate.py", "requirements.txt") {
        Run-Colab upload -s $Session (Join-Path $Root $f) "$Remote/$f"
    }
    foreach ($f in $CrowdFiles) {
        Run-Colab upload -s $Session (Join-Path $Root "data/crowd/$f") "$Remote/data/crowd/$f"
    }

    Write-Host ">> Cài thư viện..."
    Run-Colab install -s $Session -r (Join-Path $Root "requirements.txt")

    # 4. MUSDB18 7 giây (khoảng 933 MB) tải thẳng về runtime, không qua máy local.
    Write-Host ">> Chuẩn bị MUSDB18-7-WAV và backend pt-spleeter..."
    Exec-Remote @"
import os, pathlib, shutil, subprocess, urllib.request, zipfile
os.chdir('$Remote')
target = pathlib.Path('data/MUSDB18-7-WAV')
if not (target / 'train').is_dir():
    archive = pathlib.Path('/content/MUSDB18-7-WAV.zip')
    if not archive.is_file():
        r = subprocess.run(['wget', '-q', '-O', str(archive) + '.part', '$MusdbUrl'], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit('Tải MUSDB lỗi: ' + r.stderr)
        os.replace(str(archive) + '.part', archive)
    tmp = pathlib.Path('/content/musdb_unzip')
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp)
    # Tìm thư mục có train/ và test/, dù zip có thư mục gốc hay không.
    root = next(p for p in [tmp, *tmp.rglob('*')] if (p / 'train').is_dir() and (p / 'test').is_dir())
    shutil.move(str(root), str(target))
print('train:', len(list((target / 'train').iterdir())), 'test:', len(list((target / 'test').iterdir())))
backend = pathlib.Path('backend'); backend.mkdir(exist_ok=True)
for name in ('unet.py', 'splitter.py', 'tf2pytorch.py'):
    if not (backend / name).is_file():
        urllib.request.urlretrieve('https://raw.githubusercontent.com/dcyoung/pt-spleeter/$Backend/' + name, backend / name)
print('backend:', sorted(os.listdir(backend)))
"@ 1200 2

    # 4b. Tiếng khán giả để train (CrowdioSet), chỉ khi -Crowd.
    $crowdArg = ""
    if ($Crowd) {
        Write-Host ">> Tải $CrowdCount bản thu khán giả CrowdioSet (split train)..."
        Exec-Remote @"
import csv, io, os, pathlib, re, shutil, urllib.parse, urllib.request
os.chdir('$Remote')
base = 'https://huggingface.co/datasets/enricguso/crowdioset/resolve/main/'
meta = list(csv.DictReader(io.StringIO(urllib.request.urlopen(base + 'crowdioset_metadata.csv').read().decode('utf-8'))))
reserved = {'199277', '365132'}  # bản thu khán giả của validation/test trong evaluate.py
def usable(row):
    sound = re.search(r'/sounds/(\d+)/', row['url'])
    return (row['split'] == 'train' and '-nc' not in row['license']
            and 10 <= float(row['duration']) <= 60 and (sound is None or sound.group(1) not in reserved))
rows = sorted((r for r in meta if usable(r)), key=lambda r: int(r['ids']))
# Chia đều giữa events (vỗ tay, hò reo) và ambiences (tiếng ồn nền đám đông).
half = $CrowdCount // 2
chosen = [r for r in rows if r['noise_type'] == 'events'][:$CrowdCount - half] + [r for r in rows if r['noise_type'] == 'ambiences'][:half]
target = pathlib.Path('data/crowd_train'); target.mkdir(parents=True, exist_ok=True)
for r in chosen:
    dest = target / r['final_name']
    if not dest.is_file():
        path = 'train/' + r['noise_type'] + '/' + r['final_name']
        urllib.request.urlretrieve(base + urllib.parse.quote(path), str(dest) + '.part')
        os.replace(str(dest) + '.part', dest)
with open('$CrowdSources', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(chosen[0])); w.writeheader(); w.writerows(chosen)
print(len(chosen), 'bản thu:', sum(r['noise_type'] == 'events' for r in chosen), 'events,',
      sum(r['noise_type'] == 'ambiences' for r in chosen), 'ambiences;',
      round(sum(float(r['duration']) for r in chosen)), 'giây')
"@ 1200 1
        $crowdArg = ", '--crowd-dir', 'data/crowd_train'"
    }

    # 5. Checkpoint trên Drive: chỉ tải/chuyển khi chưa có.
    Write-Host ">> Kiểm tra checkpoint trên Drive..."
    Exec-Remote @"
import hashlib, os, pathlib, shutil, subprocess, sys, tarfile, urllib.request
os.chdir('$Remote')
ckpt = pathlib.Path('$DriveDir/checkpoints')
for url in ['$BsCkptUrl', '$BsCfgUrl']:
    dest = ckpt / url.split('/')[-1]
    if dest.is_file():
        print('có sẵn', dest); continue
    print('tải', dest, flush=True)
    part = pathlib.Path('/content') / (dest.name + '.part')
    r = subprocess.run(['wget', '-q', '-O', str(part), url], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit('Tải lỗi: ' + url + ' ' + r.stderr)
    shutil.copyfile(part, dest)

spleeter = ckpt / 'spleeter_2stems_v1_4_0.pt'
if spleeter.is_file():
    print('có sẵn', spleeter)
else:
    print('chuyển trọng số Spleeter TF sang PyTorch...', flush=True)
    archive = pathlib.Path('/content/2stems.tar.gz')
    urllib.request.urlretrieve('https://github.com/deezer/spleeter/releases/download/v1.4.0/2stems.tar.gz', archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != 'f3a90b39dd2874269e8b05a48a86745df897b848c61f3958efc80a39152bd692':
        raise SystemExit('Trọng số Spleeter sai SHA-256')
    tf_dir = pathlib.Path('/content/spleeter_tf'); tf_dir.mkdir(exist_ok=True)
    with tarfile.open(archive) as t:
        for name in ('model.index', 'model.data-00000-of-00001'):
            with t.extractfile(name) as src, (tf_dir / name).open('wb') as dst:
                shutil.copyfileobj(src, dst)
    deps = pathlib.Path('/content/tf_deps')
    if not (deps / 'tensorflow').is_dir():
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--target', str(deps), 'tensorflow-cpu==2.20.0'], check=True)
    code = ('from model import SpleeterSeparator; '
            "SpleeterSeparator('/content/spleeter_tf/model', 'backend').save_checkpoint('/content/spleeter.pt')")
    env = dict(os.environ, PYTHONPATH=str(deps), CUDA_VISIBLE_DEVICES='-1')
    r = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit('Chuyển lỗi: ' + r.stderr[-3000:])
    shutil.copyfile('/content/spleeter.pt', spleeter)
    print('đã lưu', spleeter)
print(sorted(os.listdir(ckpt)))
"@ 1800 1

    # 5b. Mẫu khán giả từ bản thu khác cho bộ lọc trước khi tách.
    $prefilterArg = ""
    if ($Prefilter) {
        Exec-Remote @"
import os, pathlib, urllib.request
os.chdir('$Remote')
dest = pathlib.Path('data/crowd_profile/0000054_Initial_Applause.wav'); dest.parent.mkdir(parents=True, exist_ok=True)
if not dest.is_file():
    urllib.request.urlretrieve('https://huggingface.co/datasets/enricguso/crowdioset/resolve/main/train/events/0000054_Initial_Applause.wav', dest)
print('mẫu khán giả khác:', dest, dest.stat().st_size, 'byte')
"@ 600 1
        $prefilterArg = ", '--prefilters', 'none', 'oracle', 'wiener', 'nmf', '--other-profile', 'data/crowd_profile/0000054_Initial_Applause.wav'"
    }

    if ($UseCheckpoint) {
        Exec-Remote "import os; assert os.path.isfile('$Finetuned'), 'Không thấy $Finetuned'; print('dùng', '$Finetuned')" 60
    } else {
    # 6. Train. Log ghi thẳng lên Drive.
    Write-Host ">> Train ($Steps bước)..."
    Exec-Remote @"
import os, subprocess
os.chdir('$Remote')
cmd = ['python', 'train.py', '--data', 'data/MUSDB18-7-WAV',
       '--checkpoint', '$DriveDir/checkpoints/spleeter_2stems_v1_4_0.pt', '--backend-dir', 'backend',
       '--output', '$Finetuned', '--steps', '$Steps', '--tracks', '$Tracks',
       '--batch-size', '$BatchSize', '--lr', '$Lr'$crowdArg]
with open('$TrainLog', 'w', encoding='utf-8') as log:
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
print(open('$TrainLog', encoding='utf-8').read()[-4000:])
if r.returncode != 0:
    raise SystemExit('train.py lỗi, mã ' + str(r.returncode))
"@ 3600
    }

    # 7. Chấm U-Net gốc, U-Net fine-tune và BS-RoFormer trên cùng bài.
    Write-Host ">> Chấm trên split $Split..."
    Exec-Remote @"
import os, subprocess
os.chdir('$Remote')
cmd = ['python', 'evaluate.py', '--data', 'data', '--checkpoints', '$DriveDir/checkpoints',
       '--backend-dir', 'backend', '--models', 'unet11k', 'unet_finetuned', 'bsroformer',
       '--finetuned', '$Finetuned', '--split', '$Split', '--output', '$EvalDir'$prefilterArg]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-6000:]); print(r.stderr[-3000:])
if r.returncode != 0:
    raise SystemExit('evaluate.py lỗi, mã ' + str(r.returncode))
"@ 3600

    # 8. Tải bản sao nhỏ về máy.
    Write-Host ">> Tải số liệu về $LocalOut ..."
    New-Item -ItemType Directory -Path $LocalOut | Out-Null
    if (-not $UseCheckpoint) {
        Run-Colab download -s $Session $TrainLog (Join-Path $LocalOut "train.log")
        Run-Colab download -s $Session ($Finetuned -replace '\.pt$', '.json') (Join-Path $LocalOut "train.json")
    }
    $evalFiles = @("matrix.csv", "phase.csv", "stft_check.json")
    if ($Prefilter) { $evalFiles += "prefilter.csv" }
    foreach ($f in $evalFiles) {
        Run-Colab download -s $Session "$EvalDir/$f" (Join-Path $LocalOut $f)
    }
    if ($Crowd) { Run-Colab download -s $Session $CrowdSources (Join-Path $LocalOut "crowd_sources.csv") }
    Write-Host ">> Xong. Drive: $Finetuned, $EvalDir. Máy: $LocalOut"
}
finally {
    if (-not $KeepSession) {
        Write-Host ">> Tắt session $Session..."
        & colab stop -s $Session 2>&1 | Out-Null
    }
}
