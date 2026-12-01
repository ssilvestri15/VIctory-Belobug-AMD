# Starts the title with the settings this fork is played with (README.md, "How to run it").
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, about a third slower
# -Fsr4K        PC FidelityFX at 3840x2160 (quality, balanced or performance): FSR 4.1.2 where AMD's SDK offers it for the card, FSR 3.1 otherwise
# -Build        target\diag (the default, the build all measurements are of) or target\release
#               Light DRED is requested by default for diag and requires --features diagnostics.
# -Console      series-x or series-s (the Series S profile: 1080p output, less video memory)
# -NoFrameGen   without NVIDIA DLSS Frame Generation (on by default with DLSS, RTX 40 and later: 2x the frames
#               shown, 20-24 a second on an RTX 4060 Laptop where ~10 are rendered, runs 289-292)
# -FrameGen     (kept for older command lines: frame generation is on by default)
# -More         other settings: -More @{VICTORY_PANEL='1'}
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [switch]$FrameGen,
    [switch]$NoFrameGen,
    [ValidateSet('quality', 'balanced', 'performance')][string]$Fsr4K,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [ValidateSet('series-x', 'series-s')][string]$Console,
    [hashtable]$More = @{}
)
$settings = @{
    VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_RELAY = '2'; VICTORY_WIDE_BACK = '1'; VICTORY_CARD_REHASH_RUNS = '1'
    # VICTORY_CARD_STEPS off: done on the card, the fills of descriptor tables' constant buffers gave the
    # skin and face shaders stale values (runs 93-103: faces black for seconds with 1 or 2, mostly right with
    # 0). It is dear: at the prison window 131 ms a frame against 85 with 2 (runs 122, 124). For speed over
    # faces: -More @{VICTORY_CARD_STEPS='2'}.
    VICTORY_JOIN_COPIES = '1'; VICTORY_INDIRECT_WINDOW = '1'; VICTORY_RELAY_COPY = '1'; VICTORY_CARD_STEPS = '0'
    # A constant buffer's fill does not wait for flights whose declared shader writes cover it if no shader
    # write landed in its 256-byte parts in the last 600 frames (3; 2 asks the same of its page, 1 also
    # skips bytes the title rewrote). At the prison window 131 ms a frame with 2 (run 122), 109 and 88 with
    # 3 (runs 131-132), against 85 with card steps on; Lucia's face right in run 132, as with 2.
    VICTORY_FILL_TITLE = '3'
    VICTORY_INDIRECT_BATCH = '2'; VICTORY_MAP_THREADS = '1'; VICTORY_TITLE_PRIORITIES = '0'; VICTORY_CARD_AWAKE = '1'
    VICTORY_SHOW_AFTER = '1'; VICTORY_AMBIENT = '0.8'
}
if ($Build -eq 'diag') { $settings.VICTORY_D3D12_DRED = 'light' }
if ($Safe) {
    $settings.VICTORY_UNDER_WIDE = '0'; $settings.VICTORY_LAND_ECHO = '0'
} else {
    $settings.VICTORY_THIN = '1'; $settings.VICTORY_JOIN_PARTS = '8'; $settings.VICTORY_UPLOAD_AHEAD = '1'
    # As the VIctory-NVIDIA fork plays (RTX 4060 Laptop, runs 52-53: the window scene ~113 ms a frame
    # instead of 124-142, 5.9 GB of video memory instead of 6.7, the picture the same).
    $settings.VICTORY_SYNC_IN_PLACE = '1'; $settings.VICTORY_SYNC_FINE = '1'; $settings.VICTORY_SPANS_QUICK = '1'
    $settings.VICTORY_TEXTURE_POOL = '1'; $settings.VICTORY_RIPE_BLOCKS = '0'; $settings.VICTORY_TEXTURE_STAGE_MS = '16'
    $settings.VICTORY_POOL_SMALL = '0'; $settings.VICTORY_CARD_BUFFERS_MIN_KB = '64'
    # Textures picked by index: up to 93 % of the card's budget (blocks emptied whole near it keep the card
    # under it: runs 289-292 at 6.8-6.9 GB of 7.19), 128 ms and 256 MB a frame for the texture pass (16 ms
    # left faces' textures seconds late at each new shot). Uploads ahead of the lists keep their two threads:
    # with four the waitress's face came out as confetti for a whole scene in 2 runs of 7 (288, 293).
    $settings.VICTORY_TEXTURE_ROOM_PERCENT = '93'; $settings.VICTORY_TEXTURE_STAGE_MS = '128'
    $settings.VICTORY_TEXTURE_STAGE_MB = '256'
    # Constant buffers read by shaders in place through raw views of 64 KiB (runs 152-159: ~5-10 ms), and
    # what shaders write into the skinning rings, the 45 MB buffer and the page pool not brought back to
    # title memory (the title does not read it there: runs 159-162, picture the same, copy-back 23 -> 1 MB).
    $settings.VICTORY_CBV_SLOTS = '1'; $settings.VICTORY_CBV_SLOTS_WIDE = '1'; $settings.VICTORY_PIPELINE_BOOK = '1'
    $settings.VICTORY_NO_BACK = '16fc640000+3200000,16ff840000+1900000,960710000+2d00000,963410000+5265c0,1600000000+200000000'
    # Renderer ports 1, 2, 5 and 7: the title's 32-bit graphics heap, its descriptor records and its
    # constant buffers read by the card in place (runs 93-109 had them: 100-250 ms a frame in the opening
    # cutscene; runs 111-112 without: 300-1,600 ms).
    $settings.VICTORY_PORT_CONSTANTS = '1'; $settings.VICTORY_PORT_DESCRIPTORS = '1'; $settings.VICTORY_PORT_CBV = '1'
    $settings.VICTORY_PORT_GUARD = '1'; $settings.VICTORY_PORT_JOURNAL = '1'
    # Windows outside buffers in card memory while the card is under 88% of its budget (runs 58-59: ~5 ms).
    $settings.VICTORY_WINDOWS_BAR_MB = '1024'; $settings.VICTORY_WINDOWS_ROOM_PERCENT = '88'
    # The title's own upscaler, as on Series X: on Series S it picks AMD FSR 4, a network in fp8 that
    # costs this card some 12 ms a frame (run 61) and brings a 20 MB buffer up and back every frame
    # (run 64: ~78 ms a frame instead of ~92, the picture alike). -Fsr4K keeps FidelityFX.
    # With NVIDIA's Streamline DLLs (VICTORY_STREAMLINE_DIR, the folder of sl.interposer.dll): DLSS
    # Super Resolution does that upscaling in FSR 4's place, from the same inputs (run 67: ~71-80 ms
    # a frame, the picture right); its swap chain is Streamline's proxy so that it sees each present.
    $sl = if ($env:VICTORY_STREAMLINE_DIR) { $env:VICTORY_STREAMLINE_DIR } else { [Environment]::GetEnvironmentVariable('VICTORY_STREAMLINE_DIR', 'User') }
    if (-not $Fsr4K -and $sl -and (Test-Path (Join-Path $sl 'sl.interposer.dll'))) {
        $settings.VICTORY_DLSS = '1'; $settings.VICTORY_UPSCALER = '7'; $settings.VICTORY_STREAMLINE_PRESENT = '1'
        $settings.VICTORY_STREAMLINE_DIR = $sl
        # Frame generation takes some hundreds of MB of the card: textures and windows leave it room
        # (run 69 without: 7.2 GB of a 7.19 GB budget, DLSS refused for want of memory).
        if (-not $NoFrameGen) {
            $settings.VICTORY_FRAMEGEN = '1'; $settings.VICTORY_FRAMEGEN_X = '2'
            $settings.VICTORY_WINDOWS_ROOM_PERCENT = '75'
        }
    } elseif (-not $Fsr4K) { $settings.VICTORY_UPSCALER = '6' }
}
if ($RayTracing) { $settings.VICTORY_BVH_BUILDER = '1' }
if ($Fsr4K) { $settings.VICTORY_FSR_4K = $Fsr4K.ToLowerInvariant() }
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

$victory = Join-Path $PSScriptRoot "..\target\$Build\victory.exe"
if (-not (Test-Path $victory)) { Write-Host "No $victory. Build it first (README.md)."; exit 1 }
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; exit 1 }
# (Other settings left over in this window go; where your files are stays.)
$paths = 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR', 'VICTORY_FIDELITYFX_DIR'
$inherited = @(Get-ChildItem Env:VICTORY_* | Where-Object { $_.Name -notin $paths })
foreach ($entry in $inherited) { Remove-Item "Env:$($entry.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
$discarded = $inherited | Where-Object {
    $_.Name -notin $More.Keys -and -not $_.Value.Equals([Environment]::GetEnvironmentVariable($_.Name))
} | Sort-Object Name
if ($discarded) {
    Write-Host "Discarded inherited values for $($discarded.Name -join ', '). Use -More to pass them explicitly."
}
$Exe = (Resolve-Path $Exe).Path
Push-Location (Join-Path $PSScriptRoot '..')   # victory.toml is looked for here
$runArgs = @('run', $Exe, '--execute')
if ($Console) { $runArgs += @('--console', $Console) }
try { & $victory @runArgs } finally { Pop-Location }
