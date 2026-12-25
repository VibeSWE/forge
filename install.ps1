# Forge installer for Windows x64 (x86_64-pc-windows-msvc).
#
#   irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1 | iex
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1))) -Version v0.1.0
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1))) -Nightly
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1))) -BinName rforge
#
# Environment:
#   FORGE_VERSION   release tag (v0.1.0), `latest` (default) or `nightly`
#   FORGE_HOME      install root (default ~\.forge)
#   FORGE_REPO      GitHub repository (default 0xtlt/forge)
#   FORGE_BIN_NAME  binary name in $FORGE_HOME\bin (default `forge`, with `rforge` alias)
#
# Downloads forge-<tag>-x86_64-pc-windows-msvc.tar.gz and SHA256SUMS.txt from
# the GitHub release, checks the archive's SHA-256, unpacks it into
# $FORGE_HOME and runs `forge setup`, as install.sh does on macOS and Linux.
# Updates later: `forge self-update`. Uses Windows' own curl.exe and tar.exe.
[CmdletBinding()]
param(
    [string]$Version = $(if ($env:FORGE_VERSION) { $env:FORGE_VERSION } else { 'latest' }),
    [switch]$Nightly,
    [string]$BinName = $(if ($env:FORGE_BIN_NAME) { $env:FORGE_BIN_NAME } else { 'forge' })
)

# Everything runs from a function, so a truncated download runs nothing.
function Install-Forge {
    param([string]$Version, [bool]$Nightly, [string]$BinName)
    $ErrorActionPreference = 'Stop'
    function Say([string]$m) { [Console]::Error.WriteLine("forge-install: $m") }
    function Fail([string]$m) { throw $m }

    function Test-ReservedBinName([string]$name) {
        $stem = if ($name -imatch '\.exe$') { $name.Substring(0, $name.Length - 4) } else { $name }
        $stem -imatch '^(cc|c\+\+|gcc|g\+\+|clang|clang\+\+|ld|lld|cargo|rustc|rustup|con|prn|aux|nul|com[1-9]|lpt[1-9])$'
    }
    function Test-ValidBinName([string]$name) {
        if ([string]::IsNullOrEmpty($name) -or $name -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') { return $false }
        $stem = if ($name -imatch '\.exe$') { $name.Substring(0, $name.Length - 4) } else { $name }
        if ([string]::IsNullOrEmpty($stem) -or $stem -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') { return $false }
        -not (Test-ReservedBinName $stem)
    }

    if ([string]::IsNullOrEmpty($BinName) -or $BinName -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') {
        Fail "invalid binary name '$BinName': must match ^[A-Za-z0-9][A-Za-z0-9._-]*$"
    }
    if ($BinName -imatch '\.exe$') {
        $BinName = $BinName.Substring(0, $BinName.Length - 4)
        if ([string]::IsNullOrEmpty($BinName) -or $BinName -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') {
            Fail "invalid binary name '$BinName': must match ^[A-Za-z0-9][A-Za-z0-9._-]*$"
        }
    }
    if (Test-ReservedBinName $BinName) {
        Fail "invalid binary name '$BinName': reserved name cannot be used"
    }
    if ($BinName -ieq 'forge') { $BinName = 'forge' }
    $binFile = "$BinName.exe"

    $repo = if ($env:FORGE_REPO) { $env:FORGE_REPO } else { '0xtlt/forge' }
    if ($repo -notmatch '^[A-Za-z0-9_-][A-Za-z0-9._-]*/[A-Za-z0-9_-][A-Za-z0-9._-]*$') {
        Fail "FORGE_REPO must look like owner/repo, got '$repo'"
    }
    $home_ = if ($env:FORGE_HOME) { $env:FORGE_HOME } else { Join-Path $HOME '.forge' }
    if ($Nightly) { $Version = 'nightly' }

    # A 64-bit x64 Windows: not 32-bit PowerShell, not Arm64 (even emulating x64).
    $arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    $native = try { (Get-CimInstance Win32_Processor -ErrorAction Stop | Select-Object -First 1).Architecture } catch { 9 }
    if ($arch -ne 'AMD64' -or $native -ne 9) {
        Fail "no prebuilt Forge for this Windows ($arch): build it from source (https://github.com/$repo#windows)"
    }
    $target = 'x86_64-pc-windows-msvc'
    $plugin = 'rustc_codegen_forge.dll'

    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
    $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
    foreach ($tool in $curl, $tar) {
        if (-not (Test-Path -LiteralPath $tool -PathType Leaf)) { Fail "$tool is required (Windows 10 1803 or later)" }
    }
    # `-q` comes first: curl then ignores a `_curlrc` (proxy, `insecure`, output options).
    function Fetch([string[]]$curlArgs) {
        & $curl -q --proto '=https' --tlsv1.2 -fsSL --retry 3 --connect-timeout 15 --max-time 300 @curlArgs
        $LASTEXITCODE -eq 0
    }

    switch -Regex ($Version) {
        '^(latest|stable|)$' {
            $url = & $curl -q --proto '=https' --tlsv1.2 -fsSL --retry 3 --connect-timeout 15 -o NUL -w '%{url_effective}' "https://github.com/$repo/releases/latest"
            if ($LASTEXITCODE -ne 0) { Fail "could not reach github.com/$repo" }
            if ($url -notmatch '/releases/tag/([^/?#]+)$') { Fail "$repo has no stable release yet; try -Nightly" }
            $tag = $Matches[1]
        }
        '^nightly$' {
            $pattern = '^nightly(-[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])(-[A-Za-z0-9][A-Za-z0-9._+-]*)?)?$'
            $page = 1
            $best = $null
            do {
                $url = "https://api.github.com/repos/$repo/releases?per_page=100&page=$page"
                $json = & $curl -q --proto '=https' --tlsv1.2 -fsSL --retry 3 --connect-timeout 15 --max-time 300 $url
                if ($LASTEXITCODE -ne 0) {
                    Fail "could not list releases for $repo. If GitHub rate-limited the request, pin a build with -Version nightly-YYYY-MM-DD"
                }
                $releases = @($json | ConvertFrom-Json | ForEach-Object { $_ })
                # Same-day builds sort by publication time, not SHA prefix.
                $best = @($best) + $releases | Where-Object {
                    $_.prerelease -and -not $_.draft -and $_.tag_name -cmatch $pattern
                } | Sort-Object { $_.tag_name.Substring(0, [Math]::Min(18, $_.tag_name.Length)) }, published_at, id -Descending |
                    Select-Object -First 1
                $page++
            } while ($releases.Count -eq 100)
            if (-not $best) { Fail "$repo has no nightly pre-release yet" }
            $tag = $best.tag_name
        }
        '^[0-9]' { $tag = "v$Version" }
        default { $tag = $Version }
    }
    if ($tag -notmatch '^[A-Za-z0-9_+][A-Za-z0-9._+-]*$') { Fail "not a release tag: $tag" }

    $asset = "forge-$tag-$target.tar.gz"
    $base = "https://github.com/$repo/releases/download/$tag"

    # Inside FORGE_HOME, so the final moves are renames on one volume.
    New-Item -ItemType Directory -Force -Path $home_ | Out-Null
    $stage = Join-Path $home_ (".install-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $stage | Out-Null
    try {
        Say "installing Forge $tag for $target into $home_"
        if (-not (Fetch @('-o', "$stage\SHA256SUMS.txt", "$base/SHA256SUMS.txt"))) { Fail "could not download $base/SHA256SUMS.txt" }
        if (-not (Fetch @('-o', "$stage\$asset", "$base/$asset"))) { Fail "could not download $base/$asset" }

        $expected = $null
        foreach ($line in Get-Content -LiteralPath "$stage\SHA256SUMS.txt") {
            $fields = $line.Trim() -split '\s+', 2
            if ($fields.Count -eq 2 -and $fields[1].TrimStart('*') -eq $asset) { $expected = $fields[0].ToLowerInvariant(); break }
        }
        if (-not $expected) { Fail "SHA256SUMS.txt does not list $asset" }
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath "$stage\$asset").Hash.ToLowerInvariant()
        if ($expected -ne $actual) {
            Fail "SHA-256 MISMATCH for $asset`n  expected $expected`n  got      $actual`nThe download is corrupt or has been tampered with. Nothing was installed."
        }
        Say "SHA-256 verified ($actual)"

        $unpacked = Join-Path $stage 'unpacked'
        New-Item -ItemType Directory -Path $unpacked | Out-Null
        & $tar -xzf "$stage\$asset" -C $unpacked
        if ($LASTEXITCODE -ne 0) { Fail "could not unpack $asset" }
        $isLink = { param($p) [bool]((Get-Item -LiteralPath $p -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) }
        foreach ($d in 'bin', 'backend') {
            $p = Join-Path $unpacked $d
            if (-not (Test-Path -LiteralPath $p -PathType Container) -or (& $isLink $p)) { Fail "$asset has an invalid $d directory" }
        }
        foreach ($f in 'bin\forge.exe', "backend\$plugin") {
            $p = Join-Path $unpacked $f
            if (-not (Test-Path -LiteralPath $p -PathType Leaf) -or (& $isLink $p)) { Fail "$asset has no $f" }
        }
        # Windows PowerShell 5.1 turns redirected native stderr into errors
        # under `Stop`, so this one call runs with `Continue`.
        $ok = & { $ErrorActionPreference = 'Continue'; & "$unpacked\bin\forge.exe" --forge-version *> $null; $LASTEXITCODE -eq 0 }
        if (-not $ok) { Fail "the forge binary in $asset does not run on this machine" }
        if ($BinName -ine 'forge') {
            $supportsBinName = & { $ErrorActionPreference = 'Continue'; & "$unpacked\bin\forge.exe" setup --supports-bin-name *> $null; $LASTEXITCODE -eq 0 }
            if (-not $supportsBinName) {
                Fail "Forge $tag does not support custom -BinName installs; install with -Nightly or a release that supports -BinName (nothing was changed)"
            }
        }

        $binNameFile = Join-Path $home_ 'bin-name'
        $prevBinName = $null
        if ((Test-Path -LiteralPath $binNameFile -PathType Leaf) -and -not (& $isLink $binNameFile)) {
            $item = Get-Item -LiteralPath $binNameFile -Force
            if ($item.Length -le 256) {
                $rawPrev = Get-Content -LiteralPath $binNameFile -TotalCount 1 -ErrorAction SilentlyContinue
                if ($null -ne $rawPrev) {
                    $rawPrev = $rawPrev.Trim()
                    if (Test-ValidBinName $rawPrev) {
                        if ($rawPrev -imatch '\.exe$') { $rawPrev = $rawPrev.Substring(0, $rawPrev.Length - 4) }
                        if ($rawPrev -ieq 'forge') { $rawPrev = 'forge' }
                        $prevBinName = $rawPrev
                    }
                }
            }
        }
        $wasDefaultInstall = ($null -eq $prevBinName) -and (Test-Path -LiteralPath (Join-Path $home_ 'bin\forge.exe') -PathType Leaf)
        function Remove-BinIfPresent([string]$path) {
            if ((Test-Path -LiteralPath $path) -and -not (Test-Path -LiteralPath $path -PathType Container)) {
                $old = Join-Path $stage ("old-" + [guid]::NewGuid().ToString('N'))
                Move-Item -LiteralPath $path -Destination $old
            }
        }

        # A running forge.exe (or a loaded backend) cannot be replaced, but it
        # can be renamed: move the old file aside, then move the new one in.
        function Install-File([string]$from, [string]$to) {
            $dir = Split-Path -Parent $to
            New-Item -ItemType Directory -Force -Path $dir | Out-Null
            if (& $isLink $dir) { Fail "refusing to install into symlinked directory: $dir" }
            if (Test-Path -LiteralPath $to) {
                $old = Join-Path $stage ("old-" + [guid]::NewGuid().ToString('N'))
                Move-Item -LiteralPath $to -Destination $old
            }
            Move-Item -LiteralPath $from -Destination $to
        }
        foreach ($sub in Get-ChildItem -LiteralPath "$unpacked\backend" -Directory -Force) {
            $extra = Join-Path $sub.FullName $plugin
            if (-not (Test-Path -LiteralPath $extra)) { continue }
            if ((& $isLink $sub.FullName) -or (& $isLink $extra) -or -not (Test-Path -LiteralPath $extra -PathType Leaf)) {
                Fail "$asset has an invalid backend file: $extra"
            }
            if ($sub.Name -notmatch '^[A-Za-z0-9_+][A-Za-z0-9._+-]*$') { Fail "$asset has an invalid backend directory: $($sub.Name)" }
            Install-File $extra (Join-Path $home_ "backend\$($sub.Name)\$plugin")
        }
        Install-File "$unpacked\backend\$plugin" (Join-Path $home_ "backend\$plugin")
        $binPath = Join-Path $home_ "bin\$binFile"
        if ($BinName -ieq 'forge') {
            $rforgeStaged = Join-Path $stage 'rforge.exe'
            Copy-Item -LiteralPath "$unpacked\bin\forge.exe" -Destination $rforgeStaged -Force
            Install-File "$unpacked\bin\forge.exe" $binPath
            Install-File $rforgeStaged (Join-Path $home_ 'bin\rforge.exe')
            if (Test-Path -LiteralPath $binNameFile) {
                Remove-Item -LiteralPath $binNameFile -Force
            }
            if ($prevBinName -and ($prevBinName -ine 'forge') -and ($prevBinName -ine 'rforge')) {
                Remove-BinIfPresent (Join-Path $home_ "bin\$prevBinName.exe")
            }
        } else {
            Install-File "$unpacked\bin\forge.exe" $binPath
            $binNameStaged = Join-Path $stage 'bin-name'
            [IO.File]::WriteAllText($binNameStaged, "$BinName`n")
            Install-File $binNameStaged $binNameFile
            Remove-BinIfPresent (Join-Path $home_ 'bin\forge.exe')
            if ($wasDefaultInstall -and ($BinName -ine 'rforge')) {
                Remove-BinIfPresent (Join-Path $home_ 'bin\rforge.exe')
            }
            if ($prevBinName -and ($prevBinName -ine $BinName) -and ($prevBinName -ine 'forge')) {
                Remove-BinIfPresent (Join-Path $home_ "bin\$prevBinName.exe")
            }
        }
        # An archive without a manifest must not leave the previous release's.
        $manifest = Join-Path $home_ 'manifest.json'
        if (Test-Path -LiteralPath "$unpacked\manifest.json" -PathType Leaf) {
            Install-File "$unpacked\manifest.json" $manifest
        } elseif (Test-Path -LiteralPath $manifest) {
            Remove-Item -LiteralPath $manifest -Force
        }

        # The primary rustc toolchain the backend needs (stable 1.101.0 on
        # multi-toolchain releases; the other bundled toolchains are picked
        # up when present).
        $toolchain = $null
        if (Test-Path -LiteralPath $manifest) {
            $toolchain = (Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json).rustc_toolchain
        }
        if ($toolchain) {
            if ($toolchain -notmatch '^[A-Za-z0-9_][A-Za-z0-9._-]*$') { Fail "manifest.json names an invalid toolchain: $toolchain" }
            if (Get-Command rustup -ErrorAction SilentlyContinue) {
                Say "installing the $toolchain toolchain the backend needs (rustup)"
                # clippy and rustfmt: `forge clippy` and `forge fmt` run them.
                $components = if ($toolchain -like '*nightly*') {
                    @('--component', 'rustc-dev', '--component', 'llvm-tools', '--component', 'rust-src', '--component', 'clippy', '--component', 'rustfmt')
                } else {
                    @('--component', 'llvm-tools', '--component', 'clippy', '--component', 'rustfmt')
                }
                & rustup toolchain install $toolchain --profile minimal @components | Out-Host
                if ($LASTEXITCODE -ne 0) { Say "warning: rustup could not install $toolchain" }
            } else {
                Say "warning: rustup not found; Forge needs the $toolchain toolchain (https://rustup.rs)"
            }
        }

        $oldHome = $env:FORGE_HOME
        $oldBackend = $env:FORGE_BACKEND
        try {
            $env:FORGE_HOME = $home_
            Remove-Item Env:FORGE_BACKEND -ErrorAction SilentlyContinue
            & $binPath setup | Out-Host
            if ($LASTEXITCODE -ne 0) { Fail "$BinName setup failed; run ``$binPath doctor`` for details" }
        } finally {
            $env:FORGE_HOME = $oldHome
            if ($null -ne $oldBackend) { $env:FORGE_BACKEND = $oldBackend }
        }
    } finally {
        # The old forge.exe stays if it is still running; it goes with the next install.
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
        Get-ChildItem -LiteralPath $home_ -Directory -Force -Filter '.install-*' -ErrorAction SilentlyContinue |
            Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-1) } |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    }

    Say "Forge $tag is installed."
    $bin = Join-Path $home_ 'bin'
    if ($BinName -ieq 'forge') {
        $otherForge = $null
        $resolvedBin = (Resolve-Path -LiteralPath $bin).Path.TrimEnd('\')
        foreach ($cmd in Get-Command forge -CommandType Application -All -ErrorAction SilentlyContinue) {
            $candDir = (Split-Path -Parent $cmd.Source).TrimEnd('\')
            if ($candDir -ieq $resolvedBin) { continue }
            $isForge = $false
            $proc = $null
            try {
                $psi = New-Object System.Diagnostics.ProcessStartInfo
                $psi.FileName = $cmd.Source
                $psi.Arguments = '--forge-version'
                $psi.UseShellExecute = $false
                $psi.CreateNoWindow = $true
                $psi.RedirectStandardInput = $true
                $psi.RedirectStandardOutput = $true
                $psi.RedirectStandardError = $true
                $proc = [System.Diagnostics.Process]::Start($psi)
                $proc.StandardInput.Close()
                $outTask = $proc.StandardOutput.ReadToEndAsync()
                $errTask = $proc.StandardError.ReadToEndAsync()
                if ($proc.WaitForExit(2000)) {
                    $isForge = ($proc.ExitCode -eq 0)
                } else {
                    try { $proc.Kill() } catch {}
                    try { [void]$proc.WaitForExit(1000) } catch {}
                }
            } catch {
                $isForge = $false
            } finally {
                if ($null -ne $proc) { $proc.Dispose() }
            }
            if (-not $isForge) { $otherForge = $cmd.Source; break }
        }
        if ($otherForge) {
            Say "note: another 'forge' binary was found on PATH ($otherForge)"
            Say "  'rforge.exe' is also installed in $bin so you can use Forge without PATH conflicts."
            Say "  To avoid placing 'forge.exe' in $bin at all, re-run with: -BinName rforge"
        }
    }
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not (($env:Path -split ';') -contains $bin) -and -not (($userPath -split ';') -contains $bin)) {
        Write-Host "`nAdd Forge to your PATH (for new terminals):`n"
        Write-Host "    [Environment]::SetEnvironmentVariable('Path', `"$bin;`" + [Environment]::GetEnvironmentVariable('Path', 'User'), 'User')`n"
    }
    Write-Host "Windows support is experimental: set FORGE_EXPERIMENTAL_WINDOWS=1 for Forge to compile (else rustc uses LLVM):`n"
    Write-Host "    `$env:FORGE_EXPERIMENTAL_WINDOWS = '1'`n"
    if ($BinName -ieq 'forge') {
        Write-Host "Then run ``forge doctor`` (or ``rforge doctor``). Update later with ``forge self-update``."
    } else {
        Write-Host "Then run ``$BinName doctor``. Update later with ``$BinName self-update``."
    }
}

try {
    Install-Forge -Version $Version -Nightly:$Nightly -BinName $BinName
} catch {
    [Console]::Error.WriteLine("forge-install: error: $($_.Exception.Message)")
    # `exit` would close the shell of an `irm | iex` install.
    if ($PSCommandPath) { exit 1 }
    $global:LASTEXITCODE = 1
}
