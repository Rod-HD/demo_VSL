# Environment Setup

This document describes how to (re)create the project virtual environment for the
Vietnamese Sign Language Recognition project on a fresh Windows clone. It satisfies
Requirements 11.1, 11.3, and 11.6: the venv lives on the D drive, runs Python 3.11,
and all generated artifacts stay under the project root.

## Target

| Item                         | Value                                                     |
| ---------------------------- | --------------------------------------------------------- |
| Project root                 | `D:\Duy\LVCF\DACD\model\`                                 |
| Virtual environment          | `D:\Duy\LVCF\DACD\model\.venv\`                           |
| Python interpreter (in venv) | `D:\Duy\LVCF\DACD\model\.venv\Scripts\python.exe`         |
| Python version               | 3.11.x (3.10 is also accepted by the install guard, but   |
|                              | 3.11 is the default; 3.12+ and 3.13+ are rejected because |
|                              | MediaPipe wheels do not yet support them)                 |
| Drive policy                 | D drive only. The C drive system Python must not be used  |
|                              | as the target for project installs.                       |

## Prerequisite: A Python 3.11 interpreter

On Windows, the `py` launcher is the simplest way to discover what is installed:

```powershell
py -0p
```

If the output lists a `-V:3.11` entry, you are good to go and can skip the
installation step.

If 3.11 is **not** present (for example only 3.10 and 3.13 are listed), install it
to the D drive using the steps below. We avoid PATH changes so the system default
Python is unaffected.

### One-time install of Python 3.11 to `D:\Python311`

1. Download the official 64-bit Windows installer from python.org.

   ```powershell
   New-Item -ItemType Directory -Force -Path D:\Installers | Out-Null
   Invoke-WebRequest `
     -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' `
     -OutFile 'D:\Installers\python-3.11.9-amd64.exe' `
     -UseBasicParsing
   ```

2. Run the installer silently into `D:\Python311`. We disable PATH changes,
   shortcuts, the `py` launcher, docs, tests, and file associations so the install
   is self-contained and leaves the user environment alone.

   ```powershell
   Start-Process -Wait -FilePath 'D:\Installers\python-3.11.9-amd64.exe' -ArgumentList `
     '/quiet', `
     'InstallAllUsers=0', `
     'PrependPath=0', `
     'Include_launcher=0', `
     'Include_test=0', `
     'Include_doc=0', `
     'Include_dev=1', `
     'Include_pip=1', `
     'Include_tcltk=1', `
     'TargetDir=D:\Python311', `
     'AssociateFiles=0', `
     'Shortcuts=0', `
     'Include_symbols=0'
   ```

3. Verify the install.

   ```powershell
   D:\Python311\python.exe --version
   # Expected: Python 3.11.9
   ```

If you already had Python 3.11 from python.org installed elsewhere, note its
absolute interpreter path (for example
`C:\Users\<you>\AppData\Local\Programs\Python\Python311\python.exe`) and use it
in place of `D:\Python311\python.exe` below. The venv itself must still live
under the project root on D.

## Recreating the project venv

Run these commands from a fresh PowerShell session at the project root. They
deactivate any active venv, delete the existing `.venv`, and recreate it from a
3.11 interpreter.

```powershell
# 1. Make sure no venv is active in the current shell.
if (Get-Command deactivate -ErrorAction SilentlyContinue) { deactivate }

# 2. Move to the project root.
Set-Location 'D:\Duy\LVCF\DACD\model'

# 3. Remove the old venv if one exists.
if (Test-Path .\.venv) { Remove-Item -Recurse -Force .\.venv }

# 4. Create a new venv with Python 3.11.
#    Preferred when the py launcher knows about 3.11:
py -3.11 -m venv .venv
#    Fallback when py -3.11 is not available (uses the absolute path):
# & 'D:\Python311\python.exe' -m venv .venv

# 5. Verify the interpreter.
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable); print(sys.version_info[:3])"
# Expected:
#   Python 3.11.x
#   D:\Duy\LVCF\DACD\model\.venv\Scripts\python.exe
#   (3, 11, x)

# 6. Upgrade the basic packaging stack inside the venv before installing
#    project requirements.
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
```

## Activating the venv

For interactive shells:

```powershell
.\.venv\Scripts\Activate.ps1
python --version
```

For one-off commands (recommended in scripts and CI), invoke the venv interpreter
directly so there is no chance of accidentally hitting a system Python:

```powershell
.\.venv\Scripts\python.exe <command>
```

## Why Python 3.11 specifically

- MediaPipe Python wheels do not yet support Python 3.13. The pinned
  `mediapipe>=0.10.14` dependency only ships wheels for 3.9 - 3.12.
- Several heavy dependencies (mmcv, mmpose, onnxruntime-gpu) are also distributed
  primarily for 3.10 and 3.11 on Windows.
- Requirement 11.3 pins the supported range to 3.10 or 3.11. We default to 3.11
  for the longer support window.

## Sanity checks (Requirement 11.1, 11.3, 11.6)

After recreating the venv, all three checks should hold:

```powershell
# 1. Interpreter lives under the project root on D.
.\.venv\Scripts\python.exe -c "import sys, pathlib; root=pathlib.Path(r'D:\Duy\LVCF\DACD\model'); print(pathlib.Path(sys.executable).resolve().is_relative_to(root))"
# Expected: True

# 2. Version is in the supported range.
.\.venv\Scripts\python.exe -c "import sys; assert sys.version_info[:2] in {(3,10),(3,11)}; print('ok')"
# Expected: ok

# 3. Site-packages are isolated from the system Python.
.\.venv\Scripts\python.exe -c "import site; print(site.getsitepackages())"
# Expected: paths starting with D:\Duy\LVCF\DACD\model\.venv\
```

The next task (`1.2 Implement scripts/install.py venv guard`) wires these checks
into an automated guard that runs before every `pip install`.

## Troubleshooting

- **`py -3.11` is not recognised.** Install Python 3.11 using the steps above
  and use `& 'D:\Python311\python.exe' -m venv .venv` instead.
- **`Remove-Item .venv` fails with "in use".** Close any IDE that has the venv
  selected (VS Code, PyCharm) and any terminal that ran `Activate.ps1`, then
  retry.
- **Activation script is blocked by execution policy.** Run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once for your user,
  or invoke the venv Python directly via
  `.\.venv\Scripts\python.exe` instead of activating.
- **The venv creation succeeds but `python --version` reports 3.13.** A
  different Python is earlier on PATH. Always invoke
  `.\.venv\Scripts\python.exe` explicitly.
