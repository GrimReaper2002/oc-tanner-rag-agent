# Convenience task runner (Windows-first). Usage: .\tasks.ps1 <task>
#   ingest | run | test | eval
param([Parameter(Position = 0)][string]$Task = "help")

$py = ".\.venv\Scripts\python.exe"

switch ($Task) {
    "ingest" { & $py -m scripts.ingest --source data/acme_corp_customer_policies.txt }
    "run"    { & $py -m uvicorn app.main:app --reload --port 8000 }
    "test"   { & $py -m pytest }
    "eval"   { & $py -m scripts.eval }
    default  { Write-Host "tasks: ingest | run | test | eval" }
}
