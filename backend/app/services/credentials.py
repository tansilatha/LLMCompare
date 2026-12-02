from cryptography.fernet import Fernet, InvalidToken

from app.config import settings


class CredentialEncryptionError(RuntimeError):
    pass


def _fernet() -> Fernet:
    key_setting = settings.model_credential_encryption_key
    if key_setting is None or not key_setting.get_secret_value():
        raise CredentialEncryptionError(
            "Model credential encryption is not configured. "
            "Set MODEL_CREDENTIAL_ENCRYPTION_KEY in the backend environment."
        )

    try:
        return Fernet(key_setting.get_secret_value().encode("ascii"))
    except (UnicodeEncodeError, ValueError) as exc:
        raise CredentialEncryptionError(
            "MODEL_CREDENTIAL_ENCRYPTION_KEY must be a valid Fernet key."
        ) from exc


def encrypt_model_api_key(api_key: str) -> str:
    try:
        return _fernet().encrypt(api_key.encode("utf-8")).decode("ascii")
    except UnicodeEncodeError as exc:
        raise CredentialEncryptionError(
            "The model API key could not be encoded for secure storage."
        ) from exc


def decrypt_model_api_key(encrypted_api_key: str) -> str:
    try:
        return _fernet().decrypt(encrypted_api_key.encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeDecodeError, UnicodeEncodeError, ValueError) as exc:
        raise CredentialEncryptionError(
            "The stored model API key could not be decrypted. "
            "Verify that MODEL_CREDENTIAL_ENCRYPTION_KEY has not changed."
        ) from exc
