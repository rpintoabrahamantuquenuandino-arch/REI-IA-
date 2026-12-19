$ErrorActionPreference = 'Stop'

$root = [System.IO.Path]::GetFullPath($PSScriptRoot)
$target = Join-Path $root '.venv\Scripts\pythonw.exe'
$launcher = Join-Path $root 'launch_rei.pyw'
$icon = Join-Path $root 'assets\rei_pet\rei_icon.ico'
$desktop = [Environment]::GetFolderPath('Desktop')
$shortcutPath = Join-Path $desktop 'Rei Ayanami.lnk'

foreach ($path in @($target, $launcher, $icon)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "No existe el archivo requerido: $path"
    }
}

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $target
$shortcut.Arguments = "`"$launcher`""
$shortcut.WorkingDirectory = $root
$shortcut.IconLocation = "$icon,0"
$shortcut.Description = 'Asistente Virtual IA - Rei Ayanami'
$shortcut.Save()

Write-Host "Acceso directo creado: $shortcutPath"
