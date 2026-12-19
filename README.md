# Rei Ayanami Desktop Assistant

Asistente de inteligencia artificial para Windows basado en OpenUltron. Rei ofrece interacción por voz, lectura y control de pantalla, herramientas para el escritorio y un avatar animado que refleja su estado. El backend de voz y la interfaz HUD se ejecutan localmente; los mensajes pueden enviarse al proveedor de IA que configures.

## Requisitos

- Windows 10 u 11
- Python 3.11–3.13; se recomienda [uv](https://docs.astral.sh/uv/)
- Node.js 22 o posterior
- Micrófono. Ollama es opcional para usar modelos locales.

## Instalación rápida

Desde la carpeta del proyecto:

```powershell
uv sync --extra desktop --extra voice --extra ultron-desktop --extra browser
Set-Location frontend
npm install
Set-Location ..
```

También puedes instalar las dependencias Python con `pip install -e ".[desktop,voice,ultron-desktop,browser]"`.

Configura tu proveedor copiando `cloud-keys.env.example` a `~/.openjarvis/cloud-keys.env` (en Windows, `%USERPROFILE%\.openjarvis\cloud-keys.env`) y reemplazando el valor de ejemplo por tu clave privada:

```env
ULTRON_PROVIDER=nvidia
NVIDIA_API_KEY=nvapi-tu-clave-aqui
ULTRON_BRAIN_MODEL=z-ai/glm-5.3-flash
ULTRON_VOICE=es-CL-CatalinaNeural
ULTRON_VOICE_FALLBACK=es-ES-ElviraNeural
```

No subas el archivo de configuración personal. El ejemplo versionado no contiene credenciales válidas.

Para crear el acceso directo **Rei Ayanami** en el escritorio, ejecuta:

```powershell
powershell -ExecutionPolicy Bypass -File .\crear_acceso_escritorio.ps1
```

También puedes iniciar con `Iniciar Rei.cmd`. `launch_rei.pyw --open` solicita abrir el HUD junto con el asistente.

## Avatar y créditos

Los sprites de `assets/rei_pet/` y el ícono de Rei se basan en el proyecto [Chris-zzj/codex-pet-rei](https://github.com/Chris-zzj/codex-pet-rei). Se incluyen con atribución y para uso no comercial, conforme a las condiciones indicadas por el proyecto de origen. Rei Ayanami y los elementos de *Neon Genesis Evangelion* pertenecen a sus respectivos titulares.

El asistente y el código base derivan de [codeWithNitish01/OpenUltron](https://github.com/codeWithNitish01/OpenUltron), distribuido bajo Apache License 2.0 (ver [LICENSE](LICENSE)). Consulta también [NOTICE](NOTICE) para atribuciones adicionales. Las licencias de los recursos de terceros siguen siendo aplicables.

## Privacidad

La configuración y los datos de ejecución se guardan en el perfil del usuario. La transcripción y las solicitudes a proveedores externos dependen del modo y proveedor seleccionados. Protege tus credenciales y revisa los permisos antes de activar herramientas que controlen aplicaciones o la pantalla.
