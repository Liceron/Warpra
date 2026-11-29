//! `warpra-server` binary: `serve` (default), `healthcheck`, `migrate`, `check-config`.

use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};
use warpra_server::{process_env, FileConfig, Server, Settings};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Parser)]
#[command(name = "warpra-server", version, about = "HTTP server for warpra graphs")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run the server until SIGTERM / Ctrl-C (default).
    Serve,
    /// GET http://127.0.0.1:$WARPRA_PORT{mount_prefix}/ok; exit 0 on 200, else 1.
    Healthcheck,
    /// Apply database migrations and exit.
    Migrate,
    /// Validate the configuration, print the resolved graphs and exit.
    CheckConfig,
}

fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let json = process_env()("WARPRA_LOG_FORMAT").is_some_and(|v| v.eq_ignore_ascii_case("json"));
    if json {
        tracing_subscriber::fmt().with_env_filter(filter).json().init();
    } else {
        tracing_subscriber::fmt().with_env_filter(filter).init();
    }
}

async fn healthcheck() -> bool {
    let env = process_env();
    let Ok(settings) = Settings::from_env(&env, None) else { return false };
    let prefix = if settings.config_path.is_file() {
        FileConfig::load(&settings.config_path, &env).ok().and_then(|f| f.http.mount_prefix).unwrap_or_default()
    } else {
        String::new()
    };
    let path = format!("{prefix}/ok");
    let fut = async {
        let mut s = tokio::net::TcpStream::connect(("127.0.0.1", settings.port)).await.ok()?;
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes()).await.ok()?;
        let mut buf = vec![0u8; 64];
        let n = s.read(&mut buf).await.ok()?;
        let head = String::from_utf8_lossy(&buf[..n]).to_string();
        Some(head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200"))
    };
    matches!(tokio::time::timeout(Duration::from_secs(2), fut).await, Ok(Some(true)))
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let cmd = cli.command.unwrap_or(Command::Serve);
    if matches!(cmd, Command::Healthcheck) {
        return if healthcheck().await { ExitCode::SUCCESS } else { ExitCode::from(1) };
    }
    init_logging();
    let server = match Server::builder().build() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("configuration error: {e}");
            return ExitCode::from(2);
        }
    };
    let result = match cmd {
        Command::Serve => server.serve().await,
        Command::Migrate => server.migrate().await,
        Command::CheckConfig => server.check().await.map(|graphs| {
            for (id, kind) in graphs {
                println!("{id}\t{kind}");
            }
        }),
        Command::Healthcheck => unreachable!("handled above"),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            tracing::error!(error = %e, "warpra-server failed");
            eprintln!("{e}");
            ExitCode::from(e.exit_code() as u8)
        }
    }
}
