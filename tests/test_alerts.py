"""Incident email alert sender tests (dry-run and mocked SMTP)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.monitoring.alerts import send_retrain_alert


def test_dry_run_writes_eml_and_html_without_claiming_sent(tmp_path: Path) -> None:
    result = send_retrain_alert(
        subject="Paris24 Drift Alert",
        summary="Detected drift in delegation size features.",
        metrics={"max_psi": 0.42, "v1_mae": 2.1, "v2_mae": 1.9},
        drifted_features=["n_athletes", "n_events_entered"],
        wandb_url="https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops",
        dry_run=True,
        out_dir=str(tmp_path),
    )

    assert result["status"] == "SAVED_DRY_RUN"
    assert result["status"] != "SENT"

    eml_files = list(tmp_path.glob("*.eml"))
    html_files = list(tmp_path.glob("*.html"))
    assert len(eml_files) >= 1, "Expected dry-run .eml file"
    assert len(html_files) >= 1, "Expected dry-run .html file"

    eml_text = eml_files[0].read_text(encoding="utf-8")
    html_text = html_files[0].read_text(encoding="utf-8")
    assert "Paris24 Drift Alert" in eml_text
    assert "n_athletes" in html_text
    assert "0.42" in html_text
    assert "\u2014" not in html_text


def test_missing_smtp_env_never_fakes_sent(tmp_path: Path, monkeypatch) -> None:
    for var in ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "ALERT_TO_EMAIL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("src.monitoring.alerts._load_dotenv_if_available", lambda: None)

    result = send_retrain_alert(
        subject="Paris24 Missing SMTP Test",
        summary="No credentials present.",
        metrics={"max_psi": 0.31},
        drifted_features=["n_athletes"],
        dry_run=False,
        out_dir=str(tmp_path),
    )

    assert result["status"] != "SENT"
    assert len(list(tmp_path.glob("*.eml"))) >= 1
    assert len(list(tmp_path.glob("*.html"))) >= 1


def test_mocked_smtp_verifies_tls_headers_and_html_body(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("src.monitoring.alerts._load_dotenv_if_available", lambda: None)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "bot@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret-token")
    monkeypatch.setenv("ALERT_TO_EMAIL", "ops@example.com")

    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_smtp
    mock_smtp.__exit__.return_value = False

    with patch("src.monitoring.alerts.smtplib.SMTP", return_value=mock_smtp) as smtp_cls:
        result = send_retrain_alert(
            subject="Paris24 Live SMTP Test",
            summary="Model retrained after drift.",
            metrics={"max_psi": 0.55, "candidate_mae": 1.85},
            drifted_features=["n_athletes"],
            wandb_url="https://forge.coreweave.com/wandb/chanmed002-esi-sba/paris24-mlops",
            dry_run=False,
            out_dir=str(tmp_path),
        )

    assert result["status"] == "SENT"
    smtp_cls.assert_called_once_with("smtp.example.com", 587, timeout=30)
    mock_smtp.starttls.assert_called_once()
    mock_smtp.login.assert_called_once_with("bot@example.com", "secret-token")
    mock_smtp.send_message.assert_called_once()

    sent_msg = mock_smtp.send_message.call_args.args[0]
    assert sent_msg["Subject"] == "Paris24 Live SMTP Test"
    assert "ops@example.com" in sent_msg["To"]

    html_part = sent_msg.get_body(preferencelist=("html",))
    assert html_part is not None
    html_content = html_part.get_content()
    assert "n_athletes" in html_content
    assert "0.55" in html_content

