# Same as "run_pipeline.bat start": starts (or resumes) the model queue in the background and keeps
# the PC from idle-sleeping while it runs. Progress: run_pipeline.bat watch / status.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
& $py (Join-Path $here "pipeline.py") start
