# Installs Mimora on Windows with uv, for a user who uses a terminal.
#
# Install or upgrade:
#   powershell -ExecutionPolicy ByPass -c "irm https://github.com/vikonix/Mimora/releases/latest/download/install.ps1 | iex"
#
# Uninstall (irm | iex cannot pass arguments, so the script runs as a script block):
#   powershell -ExecutionPolicy ByPass -c "& ([scriptblock]::Create((irm https://github.com/vikonix/Mimora/releases/latest/download/install.ps1))) -Uninstall"
#
# Environment variables:
#   MIMORA_VERSION      install this exact version, for example 1.2.0rc1.
#                       After an exact version, "uv tool upgrade mimora" does
#                       not upgrade. Run this script again: with the new version
#                       in the variable, or without the variable for the newest
#                       normal version (a pre-release comes only with the variable).
#   MIMORA_NO_SHORTCUT  any value: do not create the Start menu shortcut.
#
# The models are not downloaded here: the first start of Mimora asks for them.
#
# Keep this file ASCII only: Windows PowerShell 5.1 reads a file without a BOM
# in the ANSI code page.

param(
    [switch]$Uninstall
)

# Must be the same value as APP_USER_MODEL_ID in mimora\window_icon.py and
# AppUserModelID in installer\mimora.iss. With different values, a pinned
# shortcut and the running window become two separate taskbar buttons.
$MimoraAppUserModelId = 'vikonix.Mimora'

$MimoraShortcutPath = Join-Path ([Environment]::GetFolderPath('Programs')) 'Mimora.lnk'

# Must be the same value as RUNNING_MUTEX_NAME in mimora\cli.py, which the
# running application holds, and AppMutex in installer\mimora.iss.
$MimoraRunningMutexName = 'vikonix.Mimora.Running'

function Write-MimoraStep([string]$Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-MimoraWarning([string]$Message) {
    Write-Host "WARNING: $Message" -ForegroundColor Yellow
}

# Stops the script with a message for the user. The catch at the end prints
# the line number only for other errors: those are unexpected, and the number
# helps with a report. Under this message it is only noise.
function Stop-Mimora([string]$Message) {
    $exception = New-Object Exception $Message
    $exception.Data['MimoraStop'] = $true
    throw $exception
}

# The first output of an installation: what is installed, and that it can
# take long. Without it, the first line names uv, which the user did not ask for.
function Write-MimoraBanner([string]$Package) {
    Write-Host ''
    Write-Host "Installing $Package, a local pronunciation trainer." -ForegroundColor Green
    Write-Host '  This downloads uv, Python, PyTorch and the other dependencies (up to several GB).'
    Write-Host '  Depending on the speed of your internet connection, this can take from a few'
    Write-Host '  minutes to half an hour or more. Do not close this window.'
    Write-Host ''
}

# Windows does not let uv replace or delete the files of a running program,
# and an update that fails half-way can leave a broken environment. So the
# script stops before it changes anything.
function Assert-MimoraNotRunning {
    $mutex = $null
    try {
        $running = [Threading.Mutex]::TryOpenExisting($MimoraRunningMutexName, [ref]$mutex)
    } catch [UnauthorizedAccessException] {
        # The mutex exists, but this user may not open it.
        $running = $true
    }
    if ($mutex) {
        $mutex.Dispose()
    }
    if ($running) {
        Stop-Mimora 'Mimora is running. Close it, then run this command again.'
    }
}

# Returns the full path of uv.exe, or $null. The full path is necessary
# because the uv installer changes PATH only for new terminal windows.
function Find-MimoraUv {
    $command = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($command) {
        return $command.Source
    }
    # The directories where the official uv installer puts uv.exe, in the
    # order that the installer itself uses.
    $candidates = @()
    if ($env:UV_INSTALL_DIR) { $candidates += $env:UV_INSTALL_DIR }
    if ($env:XDG_BIN_HOME) { $candidates += $env:XDG_BIN_HOME }
    $candidates += (Join-Path $env:USERPROFILE '.local\bin')
    foreach ($directory in $candidates) {
        $path = Join-Path $directory 'uv.exe'
        if (Test-Path -LiteralPath $path) {
            return $path
        }
    }
    return $null
}

function Install-MimoraUv {
    Write-MimoraStep 'Installing uv (the official installer from Astral)'
    # A child process, so that the variables and functions of the uv
    # installer do not mix with the ones of this script.
    # Out-Host: the messages of the uv installer go to the screen. Without it
    # they become output of this function, and the caller gets them and the
    # path of uv.exe together as one value.
    & powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex" | Out-Host
    if ($LASTEXITCODE -ne 0) {
        Stop-Mimora "The uv installation failed (exit code $LASTEXITCODE). Read the messages above."
    }
    $uv = Find-MimoraUv
    if (-not $uv) {
        Stop-Mimora 'uv was installed, but uv.exe was not found. Open a new terminal and run this command again.'
    }
    return $uv
}

# torch and llama-server do not load without the Visual C++ runtime, and a
# clean Windows does not have it.
function Test-MimoraVcRuntime {
    # A 32-bit PowerShell sees SysWOW64 (the 32-bit runtime) under System32.
    # Sysnative is the real System32 for a 32-bit process.
    if ([Environment]::Is64BitProcess) {
        $systemDir = Join-Path $env:SystemRoot 'System32'
    } else {
        $systemDir = Join-Path $env:SystemRoot 'Sysnative'
    }
    foreach ($dll in @('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll')) {
        if (-not (Test-Path -LiteralPath (Join-Path $systemDir $dll))) {
            return $false
        }
    }
    return $true
}

function Install-MimoraVcRuntime {
    Write-MimoraStep 'Installing the Microsoft Visual C++ runtime (Windows asks for permission)'
    $installer = Join-Path ([IO.Path]::GetTempPath()) "mimora-vc_redist-$PID.x64.exe"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile $installer
        try {
            $process = Start-Process -FilePath $installer -ArgumentList '/install', '/passive', '/norestart' -Wait -PassThru
        } catch {
            # Start-Process throws when the user refuses the UAC prompt.
            Stop-Mimora 'The Visual C++ runtime was not installed. Mimora cannot start without it. Run this command again and allow the installation.'
        }
        # 1602: the user cancelled the vc_redist window. Not a failure of
        # the runtime installer, so the same message as a refused UAC prompt.
        if ($process.ExitCode -eq 1602) {
            Stop-Mimora 'The Visual C++ runtime was not installed. Mimora cannot start without it. Run this command again and allow the installation.'
        }
        # 3010: installed, a restart is required later.
        # 1638: a newer version is already installed.
        if ($process.ExitCode -notin @(0, 3010, 1638)) {
            Stop-Mimora "The Visual C++ runtime installer failed (exit code $($process.ExitCode))."
        }
    } finally {
        Remove-Item -LiteralPath $installer -Force -ErrorAction SilentlyContinue
    }
}

# Makes the uv tool bin directory available as a command in new terminals.
function Add-MimoraBinToPath([string]$Uv, [string]$BinDir) {
    $normalized = $BinDir.TrimEnd('\')
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $entries = @()
    if ($userPath) {
        $entries = $userPath -split ';' | ForEach-Object { $_.TrimEnd('\') }
    }
    if ($entries -notcontains $normalized) {
        Write-MimoraStep "Adding $BinDir to the user PATH"
        & $Uv tool update-shell
        if ($LASTEXITCODE -ne 0) {
            Write-MimoraWarning "Could not add $BinDir to PATH. The Start menu shortcut works without it."
        }
    }
    # The current window too, so that "mimora" works at once.
    Add-MimoraBinToProcessPath $BinDir
}

# Adds the uv tool bin directory to the PATH of this process only. The user
# PATH and the user's window do not change.
function Add-MimoraBinToProcessPath([string]$BinDir) {
    $normalized = $BinDir.TrimEnd('\')
    if (($env:Path -split ';' | ForEach-Object { $_.TrimEnd('\') }) -notcontains $normalized) {
        $env:Path = "$BinDir;$env:Path"
    }
}

# Writes System.AppUserModel.ID into an existing shortcut. WScript.Shell
# cannot set this property, so the call goes to the shell property store.
function Set-MimoraShortcutAppId([string]$ShortcutPath, [string]$AppId) {
    # Add-Type fails if the type already exists, for example when the script
    # runs a second time in the same window.
    if (-not ('MimoraSetup.ShortcutAppId' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

namespace MimoraSetup
{
    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    public struct PropertyKey
    {
        public Guid FormatId;
        public int PropertyId;
    }

    // Only the VT_LPWSTR form is used. The last field makes the structure
    // as large as the real PROPVARIANT on 64-bit Windows.
    [StructLayout(LayoutKind.Explicit)]
    public struct PropVariant
    {
        [FieldOffset(0)] public ushort VarType;
        [FieldOffset(8)] public IntPtr Value;
        [FieldOffset(16)] public IntPtr Reserved;
    }

    [ComImport]
    [Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IPropertyStore
    {
        void GetCount(out uint count);
        void GetAt(uint index, out PropertyKey key);
        void GetValue(ref PropertyKey key, out PropVariant value);
        void SetValue(ref PropertyKey key, ref PropVariant value);
        void Commit();
    }

    public static class ShortcutAppId
    {
        private const int GPS_READWRITE = 2;
        private const ushort VT_LPWSTR = 31;

        [DllImport("shell32.dll", CharSet = CharSet.Unicode, PreserveSig = false)]
        private static extern void SHGetPropertyStoreFromParsingName(
            string path, IntPtr bindContext, int flags, ref Guid iid,
            [MarshalAs(UnmanagedType.Interface)] out IPropertyStore store);

        public static void Set(string shortcutPath, string appId)
        {
            Guid iid = typeof(IPropertyStore).GUID;
            IPropertyStore store;
            SHGetPropertyStoreFromParsingName(shortcutPath, IntPtr.Zero, GPS_READWRITE, ref iid, out store);
            // PKEY_AppUserModel_ID
            PropertyKey key = new PropertyKey();
            key.FormatId = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3");
            key.PropertyId = 5;
            PropVariant value = new PropVariant();
            value.VarType = VT_LPWSTR;
            value.Value = Marshal.StringToCoTaskMemUni(appId);
            try
            {
                store.SetValue(ref key, ref value);
                store.Commit();
            }
            finally
            {
                Marshal.FreeCoTaskMem(value.Value);
                Marshal.ReleaseComObject(store);
            }
        }
    }
}
'@
    }
    [MimoraSetup.ShortcutAppId]::Set($ShortcutPath, $AppId)
}

function New-MimoraShortcut([string]$Uv, [string]$BinDir) {
    $target = Join-Path $BinDir 'mimora-gui.exe'
    if (-not (Test-Path -LiteralPath $target)) {
        Write-MimoraWarning "$target was not found, so no shortcut was created."
        return
    }
    Write-MimoraStep "Creating the Start menu shortcut $MimoraShortcutPath"
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($MimoraShortcutPath)
    $shortcut.TargetPath = $target
    $shortcut.WorkingDirectory = $BinDir
    $shortcut.Description = 'Mimora pronunciation trainer'
    # The uv launcher exe has no icon of its own. The icon comes with the
    # package; "Lib" in a Windows virtual environment has no version number,
    # so the path stays the same after an upgrade.
    $toolDir = (& $Uv tool dir).Trim()
    $icon = Join-Path $toolDir 'mimora\Lib\site-packages\mimora\icons\mimora.ico'
    if (Test-Path -LiteralPath $icon) {
        $shortcut.IconLocation = "$icon,0"
    }
    $shortcut.Save()

    # Without the ID the shortcut still starts Mimora. Only the taskbar
    # grouping is wrong, so a failure here does not stop the installation.
    try {
        Set-MimoraShortcutAppId $MimoraShortcutPath $MimoraAppUserModelId
    } catch {
        Write-MimoraWarning "Could not set the taskbar ID of the shortcut: $($_.Exception.Message)"
        Write-MimoraWarning 'If you pin Mimora to the taskbar, the pinned button and the window can show as two buttons.'
    }
}

function Get-MimoraDataDir {
    if ($env:MIMORA_HOME) {
        return $env:MIMORA_HOME
    }
    if ($env:APPDATA) {
        return Join-Path $env:APPDATA 'Mimora'
    }
    return Join-Path $env:USERPROFILE 'AppData\Roaming\Mimora'
}

# The update check (Invoke-MimoraTrialUpdate) writes into logs\install.log
# of the data directory: the same append-only file that install.py and the
# first start of Mimora write, so that one file tells what was installed on
# this computer and how. Each run is one section, in the format of install.py.
# UTF-8 without a BOM, as Python writes the file. Tee-Object is not used: in
# Windows PowerShell 5.1 it writes UTF-16.
function Add-MimoraLogLine([string]$Log, [string]$Line) {
    [IO.File]::AppendAllText($Log, "$Line`r`n", (New-Object Text.UTF8Encoding($false)))
}

# Returns the version and Python of the installed Mimora, for example
# "Mimora 1.2.0, Python 3.14.9", or $null when they cannot be read.
# The Python code has no double quotes: Windows PowerShell 5.1 does not
# escape them in the arguments of a native command.
function Get-MimoraInstalledVersion([string]$Uv) {
    $ErrorActionPreference = 'Continue'
    $python = Join-Path (& $Uv tool dir).Trim() 'mimora\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        return $null
    }
    $text = & $python -c 'import platform, mimora; print(''Mimora'', mimora.__version__ + '', Python'', platform.python_version())' 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $text) {
        return $null
    }
    return "$text".Trim()
}

# Installs Mimora with the same arguments into a temporary tool directory
# first, when Mimora is already installed. When uv changes the Python of a
# tool, it deletes the old environment before the new one is complete, so a
# failed update would leave no Mimora at all. When the check fails, the
# installed Mimora is not changed. The check fills the uv cache, so the
# installation after it downloads nothing again.
# A first installation has nothing to keep, so it gets no check.
# Returns the path of the log, or $null when there was no check.
function Invoke-MimoraTrialUpdate([string]$Uv, [string]$Package, [string[]]$InstallArgs) {
    $toolDir = (& $Uv tool dir).Trim()
    if (-not $toolDir -or -not (Test-Path -LiteralPath (Join-Path $toolDir 'mimora'))) {
        return $null
    }
    # Beside the real tool directory, so usually on the same disk as the uv
    # cache: uv then links the files from the cache instead of copying them.
    $trialDir = $toolDir.TrimEnd('\') + '-mimora-trial'
    $trialBin = Join-Path $trialDir 'bin'
    $logDir = Join-Path (Get-MimoraDataDir) 'logs'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $log = Join-Path $logDir 'install.log'
    # An interrupted check (Ctrl+C) leaves its directory behind. It is
    # removed here, before the next check. A file that an antivirus scan
    # still holds can stop the removal.
    if (Test-Path -LiteralPath $trialDir) {
        try {
            Remove-Item -LiteralPath $trialDir -Recurse -Force
        } catch {
            Stop-Mimora "Could not delete $trialDir, which an earlier check left. Close the programs that use it (for example an Explorer window that shows it), delete it yourself, and run this command again."
        }
    }

    Write-MimoraStep 'Checking the update in a separate environment first. The installed Mimora stays until the check passes.'
    Write-Host "  uv shows no progress bars in this step. Its messages also go to $log"
    # A blank line only between two sections, so that a new file opens with
    # the rule, as in install.py.
    if ((Test-Path -LiteralPath $log) -and (Get-Item -LiteralPath $log).Length -gt 0) {
        Add-MimoraLogLine $log ''
    }
    $rule = '======================================================================'
    Add-MimoraLogLine $log $rule
    Add-MimoraLogLine $log 'Mimora update check (install.ps1)'
    Add-MimoraLogLine $log $rule
    Add-MimoraLogLine $log "    started: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')"
    Add-MimoraLogLine $log "    requested: $Package"
    $installed = Get-MimoraInstalledVersion $Uv
    if (-not $installed) {
        $installed = 'unknown (the installed environment did not answer)'
    }
    Add-MimoraLogLine $log "    installed: $installed"
    Add-MimoraLogLine $log "    uv: $((& $Uv --version) -join ' ')"
    Add-MimoraLogLine $log "    system: $([Environment]::OSVersion.VersionString), $env:PROCESSOR_ARCHITECTURE"
    Add-MimoraLogLine $log "    command: uv tool install $($InstallArgs -join ' ')"

    $saved = @{
        UV_TOOL_DIR = $env:UV_TOOL_DIR
        UV_TOOL_BIN_DIR = $env:UV_TOOL_BIN_DIR
        Path = $env:Path
    }
    # PowerShell decodes the output of a native command in a pipeline
    # with [Console]::OutputEncoding, the OEM code page, but uv writes
    # UTF-8: a path with non-ASCII letters (a user name in Cyrillic) would
    # be garbled on the screen and in the log. A host without a console
    # refuses the change; then the output stays as it is.
    $savedEncoding = [Console]::OutputEncoding
    # Continue: with Stop, Windows PowerShell 5.1 ends the script at the
    # first line that uv writes to stderr once stderr is redirected.
    $ErrorActionPreference = 'Continue'
    try {
        try {
            [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
        } catch {
        }
        $env:UV_TOOL_DIR = $trialDir
        $env:UV_TOOL_BIN_DIR = $trialBin
        # Without it uv warns that the directory is not on PATH, which is
        # true and does not matter here.
        $env:Path = "$trialBin;$env:Path"
        # 2>&1 turns each stderr line of uv into an error record; "$_" is
        # its text. Each line goes to the screen and into the log, where it
        # gets the prefix that install.py gives the output of a command: so
        # the messages of uv are not mixed up with the lines of the section.
        & $Uv tool install @InstallArgs 2>&1 | ForEach-Object {
            $line = "$_"
            Write-Host $line
            Add-MimoraLogLine $log "    | $line"
        }
        $code = $LASTEXITCODE

        $check = 'failed'
        if ($code -eq 0) {
            # --version answers without importing torch (mimora\cli.py), so
            # it costs less than a second. It finds a broken command or a
            # broken installation of the Mimora package itself.
            # Test-Path first: calling a missing file is an error that ends
            # the script, not an exit code.
            $exe = Join-Path $trialBin 'mimora.exe'
            $version = 'mimora.exe was not created'
            $versionCode = 1
            if (Test-Path -LiteralPath $exe) {
                $version = (& $exe --version 2>&1 | ForEach-Object { "$_" }) -join ' '
                $versionCode = $LASTEXITCODE
            }
            if ($versionCode -eq 0) {
                $check = 'passed'
                Add-MimoraLogLine $log '    check: passed'
                Add-MimoraLogLine $log "    version: $version"
            } else {
                Add-MimoraLogLine $log "    check: installed, but ""mimora --version"" failed: $version"
            }
        } else {
            Add-MimoraLogLine $log "    check: failed, exit code $code"
        }
    } finally {
        try {
            [Console]::OutputEncoding = $savedEncoding
        } catch {
        }
        $env:UV_TOOL_DIR = $saved.UV_TOOL_DIR
        $env:UV_TOOL_BIN_DIR = $saved.UV_TOOL_BIN_DIR
        $env:Path = $saved.Path
    }
    $ErrorActionPreference = 'Stop'

    try {
        Remove-Item -LiteralPath $trialDir -Recurse -Force
    } catch {
        # The next check removes it. Not a reason to stop an update that
        # passed.
        Write-MimoraWarning "Could not delete $trialDir. You can delete it yourself."
    }

    if ($check -ne 'passed') {
        Add-MimoraLogLine $log '    result: the installed Mimora was not changed'
        Stop-Mimora "The update failed in the check, so the installed Mimora was not changed. Read the messages above; they are also in $log"
    }
    Write-MimoraStep 'The check passed. Replacing the installed Mimora'
    return $log
}

function Install-Mimora {
    $package = 'mimora'
    if ($env:MIMORA_VERSION) {
        $package = "mimora==$($env:MIMORA_VERSION)"
    }
    Write-MimoraBanner $package
    Assert-MimoraNotRunning
    $uv = Find-MimoraUv
    if ($uv) {
        Write-MimoraStep "Using uv: $uv"
    } else {
        $uv = Install-MimoraUv
    }

    if (Test-MimoraVcRuntime) {
        Write-MimoraStep 'The Visual C++ runtime is installed'
    } else {
        Install-MimoraVcRuntime
    }

    # uv warns after the installation when its bin directory is not on the
    # PATH of this process. The uv installer adds the directory to the user
    # PATH, but only new windows get it. Without this line, the warning
    # comes in every window that was open before uv was installed, and it
    # looks like a failed installation.
    # Add-MimoraBinToPath below still uses the user PATH to decide whether
    # "uv tool update-shell" is necessary.
    $binDir = (& $uv tool dir --bin).Trim()
    Add-MimoraBinToProcessPath $binDir

    Write-MimoraStep "Installing $package (Python, PyTorch and the dependencies, this can take several minutes)"
    # --upgrade: a second run of this script is an upgrade.
    # --managed-python: always the Python build of uv, never a Python that is
    #   already on the computer and can be a version that Mimora does not support.
    # --python 3.14: a uv tool environment ignores requires-python, so the
    #   version is named here. Every dependency has cp314 wheels for Windows,
    #   the CUDA build of torch from --torch-backend included.
    # --torch-backend auto: without it an NVIDIA computer gets a CPU-only torch.
    # --with 'preshed<3.0.14': preshed 3.0.14 breaks the spaCy pipeline load,
    #   and Mimora stops at "Initialization Failed" (explosion/spaCy#14058).
    #   The wheels up to 1.2.0rc1 do not exclude it, and the script installs
    #   them too. uv keeps the requirement, so "uv tool upgrade" keeps it.
    #   Remove it together with the bound in pyproject.toml.
    # --with 'torch<2.16': torch 2.16 removed torch.jit.script, and the English
    #   voice (Kokoro) does not start without it. The wheels up to 1.3.0 do not
    #   exclude it, and the script installs them too. Remove it together with
    #   the bound in pyproject.toml.
    $installArgs = @('--upgrade', '--managed-python', '--python', '3.14', '--torch-backend', 'auto', '--with', 'preshed<3.0.14', '--with', 'torch<2.16', $package)
    $installLog = Invoke-MimoraTrialUpdate $uv $package $installArgs
    & $uv tool install @installArgs
    if ($LASTEXITCODE -ne 0) {
        if ($installLog) {
            Add-MimoraLogLine $installLog '    result: the installation failed after the check passed'
        }
        Stop-Mimora "The Mimora installation failed (exit code $LASTEXITCODE). Read the messages above. If uv reports an unknown option, update uv ('uv self update') and run this command again."
    }

    if ($installLog) {
        $installed = Get-MimoraInstalledVersion $uv
        if (-not $installed) {
            $installed = 'Mimora, the version could not be read'
        }
        Add-MimoraLogLine $installLog "    result: installed $installed"
    }

    Add-MimoraBinToPath $uv $binDir

    if ($env:MIMORA_NO_SHORTCUT) {
        Write-MimoraStep 'MIMORA_NO_SHORTCUT is set: no shortcut was created'
    } else {
        New-MimoraShortcut $uv $binDir
    }

    Write-Host ''
    Write-Host 'Mimora is installed.' -ForegroundColor Green
    # Without mimora-gui (1.1.0 and older) or with MIMORA_NO_SHORTCUT there
    # is no shortcut, so the Start menu is named only when it has one.
    if (Test-Path -LiteralPath $MimoraShortcutPath) {
        Write-Host '  Start it from the Start menu, or run "mimora" in a new terminal.'
    } else {
        Write-Host '  Start it: run "mimora" in a new terminal.'
    }
    Write-Host '  At the first start, Mimora asks to download its models (several GB).'
    # uv keeps an exact "==" requirement, so after MIMORA_VERSION
    # "uv tool upgrade mimora" does nothing.
    if ($env:MIMORA_VERSION) {
        Write-Host '  Upgrade:   $env:MIMORA_VERSION = ''<new version>'', then run this command again'
    } else {
        Write-Host '  Upgrade:   uv tool upgrade mimora   (or run this command again)'
    }
    # The whole command: a user who ran "irm | iex" never saw this file, so
    # "the top of this script" would mean nothing to them. On its own line,
    # so that it is easy to select. Removing does not depend on the version,
    # so the latest script also removes an exact MIMORA_VERSION.
    Write-Host '  Uninstall:'
    Write-Host '    powershell -ExecutionPolicy ByPass -c "& ([scriptblock]::Create((irm https://github.com/vikonix/Mimora/releases/latest/download/install.ps1))) -Uninstall"'
}

function Uninstall-Mimora {
    Assert-MimoraNotRunning
    $uv = Find-MimoraUv
    if ($uv) {
        Write-MimoraStep 'Removing the Mimora uv tool'
        & $uv tool uninstall mimora
        if ($LASTEXITCODE -ne 0) {
            Write-MimoraWarning 'uv could not remove Mimora. Possibly it was not installed with uv.'
        }
    } else {
        Write-MimoraWarning 'uv was not found, so the Mimora uv tool was not removed.'
    }

    if (Test-Path -LiteralPath $MimoraShortcutPath) {
        Write-MimoraStep "Deleting $MimoraShortcutPath"
        Remove-Item -LiteralPath $MimoraShortcutPath -Force
    }

    # The data directory is not deleted: it can hold several GB of models
    # that a later installation uses again, and MIMORA_HOME can point to a
    # directory that also holds other files of the user.
    Write-Host ''
    Write-Host 'Mimora is uninstalled.' -ForegroundColor Green
    $dataDir = Get-MimoraDataDir
    if (Test-Path -LiteralPath $dataDir) {
        Write-Host "  The models, settings and logs stay in: $dataDir"
        Write-Host '  Delete this directory yourself if you do not need them.'
    }
    Write-Host '  uv itself stays installed. To remove it, see https://docs.astral.sh/uv/'
}

# All the work is in functions, and this is the only line that starts it.
# When "irm | iex" receives only part of the file, this line is missing and
# nothing runs.
& {
    # Inside a script block, so that "irm | iex" does not change the error
    # preference of the user's window.
    $ErrorActionPreference = 'Stop'
    # The progress bar of Invoke-WebRequest in Windows PowerShell 5.1 makes
    # the download of vc_redist many times slower.
    $ProgressPreference = 'SilentlyContinue'
    # Windows PowerShell 5.1 does not always enable TLS 1.2, and GitHub and
    # aka.ms refuse older protocols.
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    try {
        if ($Uninstall) {
            Uninstall-Mimora
        } else {
            Install-Mimora
        }
    } catch {
        # Only the message: the full PowerShell error record ("At line ...",
        # CategoryInfo, FullyQualifiedErrorId) hides it from the user. The
        # line number stays, on its own line, for a report of an unexpected
        # error. Stop-Mimora marks the expected ones, which get no number.
        # No "exit": a user who pastes "irm | iex" into an open window
        # would lose that window. The cost is that "powershell -c" ends with
        # exit code 0 after a failure; nothing reads that code.
        Write-Host ''
        Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
        $line = $_.InvocationInfo.ScriptLineNumber
        if ($line -and -not $_.Exception.Data['MimoraStop']) {
            Write-Host "  (install.ps1, line $line)" -ForegroundColor DarkGray
        }
    }
}
