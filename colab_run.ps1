# Chạy run.py (BS-RoFormer, direct hoặc cascade) từ source local trên GPU Colab bằng Colab CLI, không cần notebook.
# Cần: `colab` đã cài và đăng nhập (uv tool install google-colab-cli; chạy `colab new` một lần để đăng nhập).
#
# Ví dụ:
#   .\colab_run.ps1 -InputFile bai_hat.mp3 -OutputDir results\bai_hat                       # cascade (mặc định)
#   .\colab_run.ps1 -InputFile bai_hat.mp3 -OutputDir results\bai_hat_d -Pipeline direct -ReduceCrowd

param(
    [Parameter(Mandatory = $true)][string]$InputFile,       # file âm thanh local cần tách
    [Parameter(Mandatory = $true)][string]$OutputDir,   # thư mục local nhận kết quả (phải chưa tồn tại)
    [ValidateSet("cascade", "direct")][string]$Pipeline = "cascade",  # cascade: bỏ crowd rồi tách giọng; direct: tách thẳng
    [switch]$ReduceCrowd,                               # áp spectral gate sau khi tách (chỉ với direct)
    [string]$CrowdSample,                               # file chỉ chứa tiếng khán giả (tùy chọn)
    [string]$Gpu = "T4",                                # T4, L4, A100... tùy gói
    [string]$Session = "sep",                           # tên session Colab
    [switch]$KeepSession                                # không tắt session khi xong
)

$ErrorActionPreference = "Stop"
# Tránh lỗi mã hóa tiếng Việt của CLI trên Windows và lỗi Git Bash đổi đường dẫn.
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:MSYS_NO_PATHCONV = "1"

$Root = $PSScriptRoot
$Remote = "/content/proj"
$CkptName = "model_bs_roformer_ep_317_sdr_12.9755"
$CkptUrl = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/$CkptName.ckpt"
$CfgUrl = "https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/$CkptName.yaml"
$CrowdBase = "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v.1.0.4"
$CrowdModelFile = "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144"
$CrowdModelCfgFile = "model_mel_band_roformer_crowd"

function Run-Colab {
    # Gọi colab và dừng nếu lệnh lỗi.
    & colab @args
    if ($LASTEXITCODE -ne 0) { throw "colab $($args -join ' ') lỗi (mã $LASTEXITCODE)" }
}

function Exec-Remote([string]$Code, [int]$Timeout = 600, [int]$Retries = 0) {
    # colab exec chỉ nhận file, nên ghi code ra file tạm rồi chạy.
    # Retries > 0 chỉ dùng cho bước chạy lại được an toàn (vd. tải file bằng wget -nc);
    # Colab thỉnh thoảng trả lỗi 503 hoặc mất kết nối ở bước dài.
    $tmp = Join-Path $env:TEMP "colab_run_step.py"
    [IO.File]::WriteAllText($tmp, $Code, (New-Object Text.UTF8Encoding($false)))  # UTF-8 không BOM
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
if (-not (Test-Path $InputFile)) { throw "Không thấy file đầu vào: $InputFile" }
if (Test-Path $OutputDir) { throw "Thư mục đầu ra đã tồn tại: $OutputDir (chọn thư mục mới)" }
if ($CrowdSample -and -not $ReduceCrowd) { throw "-CrowdSample chỉ dùng cùng -ReduceCrowd" }
if ($Pipeline -eq "cascade" -and $ReduceCrowd) { throw "cascade đã tách crowd; dùng -ReduceCrowd cùng -Pipeline direct" }
if ($CrowdSample -and -not (Test-Path $CrowdSample)) { throw "Không thấy file crowd: $CrowdSample" }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$RemoteOut = "out/run_$stamp"   # tên mới mỗi lần để run.py không báo "Đầu ra đã tồn tại"
$inputName = Split-Path $InputFile -Leaf
$crowdName = if ($CrowdSample) { Split-Path $CrowdSample -Leaf } else { $null }

try {
    # 1. Tạo session GPU nếu chưa có.
    $sessions = (& colab ls 2>&1) -join "`n"
    if ($sessions -match "No active sessions" -or $LASTEXITCODE -ne 0) {
        Write-Host ">> Tạo session $Session ($Gpu)..."
        Run-Colab new -s $Session --gpu $Gpu
    } else {
        Write-Host ">> Dùng lại session $Session"
    }

    # 2. Tạo thư mục trên runtime (upload lỗi 500 nếu thư mục chưa có) rồi upload source.
    Exec-Remote "import os; os.makedirs('$Remote/checkpoints', exist_ok=True)" 60
    foreach ($f in "audio.py", "model.py", "run.py", "requirements.txt") {
        Run-Colab upload -s $Session (Join-Path $Root $f) "$Remote/$f"
    }
    Run-Colab upload -s $Session $InputFile "$Remote/$inputName"
    if ($CrowdSample) { Run-Colab upload -s $Session $CrowdSample "$Remote/$crowdName" }

    # 3. Cài thư viện.
    Write-Host ">> Cài thư viện..."
    Run-Colab install -s $Session -r (Join-Path $Root "requirements.txt")

    # 4. Tải checkpoint nếu chưa có (khoảng 639 MB).
    Write-Host ">> Kiểm tra/tải checkpoint..."
    $urls = "'$CkptUrl', '$CfgUrl'"
    if ($Pipeline -eq "cascade") { $urls += ", '$CrowdBase/$CrowdModelFile.ckpt', '$CrowdBase/$CrowdModelCfgFile.yaml'" }
    Exec-Remote @"
import os, subprocess
os.chdir('$Remote')
for url in [$urls]:
    dest = 'checkpoints/' + url.split('/')[-1]
    if os.path.exists(dest):
        print('có sẵn', dest, flush=True)
        continue
    print('tải', dest, flush=True)
    # Tải vào file .part rồi mới đổi tên, để lần tải dở không để lại checkpoint hỏng.
    r = subprocess.run(['wget', '-q', '-O', dest + '.part', url], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit('Tải lỗi: ' + url + ' ' + r.stderr)
    os.replace(dest + '.part', dest)
print(os.listdir('checkpoints'))
"@ 900 2

    # 5. Chạy run.py trên runtime.
    Write-Host ">> Chạy run.py trên GPU..."
    $crowdArgs = ""
    if ($Pipeline -eq "cascade") {
        $crowdArgs += ", '--pipeline', 'cascade', '--crowd-checkpoint', 'checkpoints/$CrowdModelFile.ckpt', '--crowd-config', 'checkpoints/$CrowdModelCfgFile.yaml'"
    }
    if ($ReduceCrowd) { $crowdArgs += ", '--reduce-crowd'" }
    if ($CrowdSample) { $crowdArgs += ", '--crowd-sample', '$crowdName'" }
    Exec-Remote @"
import os, subprocess, sys
os.chdir('$Remote')
cmd = ['python', 'run.py', 'separate', '--input', '$inputName', '--model', 'bsroformer',
       '--checkpoint', 'checkpoints/$CkptName.ckpt',
       '--model-config', 'checkpoints/$CkptName.yaml',
       '--output-dir', '$RemoteOut'$crowdArgs]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-3000:])
print(r.stderr[-3000:])
if r.returncode != 0:
    raise SystemExit('run.py lỗi, mã ' + str(r.returncode))
"@ 1800

    # 6. Tải kết quả về.
    Write-Host ">> Tải kết quả về $OutputDir ..."
    New-Item -ItemType Directory -Path $OutputDir | Out-Null
    $files = @("vocals_raw.wav", "instrumental_raw.wav", "run_metadata.json")
    if ($Pipeline -eq "cascade") { $files += "crowd_raw.wav" }
    if ($ReduceCrowd) { $files += "vocals_clean.wav", "instrumental_clean.wav", "crowd_reduction.json" }
    foreach ($f in $files) {
        Run-Colab download -s $Session "$Remote/$RemoteOut/$f" (Join-Path $OutputDir $f)
    }
    Write-Host ">> Xong. Kết quả ở $OutputDir"
}
finally {
    # 7. Tắt session để không tốn compute units, kể cả khi có lỗi.
    if (-not $KeepSession) {
        Write-Host ">> Tắt session $Session..."
        & colab stop -s $Session 2>&1 | Out-Null
    }
}
