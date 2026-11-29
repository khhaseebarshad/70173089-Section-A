# Copies Kaggle outputs (figures, tables, models, executed notebooks) from recent Downloads into <project>\_kaggle
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$dl   = Join-Path $env:USERPROFILE "Downloads"
$out  = Join-Path $root "_kaggle"
New-Item -ItemType Directory -Force -Path $out | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
$since = (Get-Date).AddHours(-4)
Get-ChildItem $dl -File | Where-Object { $_.LastWriteTime -gt $since -and $_.Name -notlike "AI101*" -and $_.Name -notlike "70177136*" } | ForEach-Object {
  $f = $_
  if ($f.Extension -eq ".ipynb") { Copy-Item $f.FullName (Join-Path $out $f.Name) -Force; Write-Host "[nb]   $($f.Name)" }
  elseif ($f.Extension -eq ".zip") {
    try {
      $z = [System.IO.Compression.ZipFile]::OpenRead($f.FullName)
      $dest = Join-Path $out $f.BaseName
      foreach ($e in $z.Entries) {
        $n = $e.FullName -replace '\\','/'
        if ($e.Name -eq "") { continue }
        if ($n -match '(^|/)figures/' -or $n -match '\.ipynb$' -or $n -match '(^|/)models/' -or $n -match '_models\.zip$' -or $n -match '^__results__') {
          $t = Join-Path $dest ($n -replace '/','\')
          New-Item -ItemType Directory -Force -Path (Split-Path $t) | Out-Null
          [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $t, $true)
        }
      }
      $z.Dispose(); Write-Host "[zip]  $($f.Name) -> _kaggle\$($f.BaseName)"
    } catch { Write-Host "[skip] $($f.Name): $($_.Exception.Message)" }
  }
}
Get-ChildItem $out -Recurse -File | Select-Object FullName, Length | Format-Table -AutoSize | Out-String -Width 300 | Out-File (Join-Path $root "collect_log.txt")
Write-Host "Done - see collect_log.txt"
