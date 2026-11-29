# Finds the Kaggle dataset zips downloaded in the last 6 hours and copies the CSVs into each task's data folder.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$dl   = Join-Path $env:USERPROFILE "Downloads"
$tmp  = Join-Path $env:TEMP "ai101_unzip"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
Get-ChildItem $dl -Filter *.zip | Where-Object { $_.LastWriteTime -gt (Get-Date).AddHours(-6) -and $_.Name -notlike "AI101*" } |
  ForEach-Object { Expand-Archive -LiteralPath $_.FullName -DestinationPath (Join-Path $tmp $_.BaseName) -Force }
$targets = @{
  "fake_job_postings.csv"                 = "B1_Fake_Job_Postings\data";
  "winemag-data-130k-v2.csv"              = "B2_Wine_Reviews\data";
  "Womens Clothing E-Commerce Reviews.csv"= "B3_Clothing_Reviews\data"
}
foreach ($name in $targets.Keys) {
  $dest = Join-Path $root $targets[$name]
  if (Test-Path (Join-Path $dest $name)) { Write-Host "[ok]   $name already in place"; continue }
  $f = Get-ChildItem $tmp -Recurse -File | Where-Object { $_.Name -eq $name } | Select-Object -First 1
  if ($f) { Copy-Item -LiteralPath $f.FullName -Destination $dest -Force; Write-Host "[copy] $name -> $($targets[$name])" }
  else    { Write-Host "[miss] $name not found in recent Downloads zips" }
}

# Pool C: unzip the newest <ID>_models*.zip from Downloads into <task>\models
$cTasks = @{ "C1" = "C1_English_Urdu_Translation"; "C2" = "C2_News_Summarisation"; "C3" = "C3_Image_Captioning" }
foreach ($id in $cTasks.Keys) {
  $z = Get-ChildItem $dl -Filter "$($id)_models*.zip" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if ($z) {
    $dest = Join-Path $root "$($cTasks[$id])\models"
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Expand-Archive -LiteralPath $z.FullName -DestinationPath $dest -Force
    Write-Host "[unzip] $($z.Name) -> $($cTasks[$id])\models"
  } else { Write-Host "[wait]  no $($id)_models.zip in Downloads yet" }
}
