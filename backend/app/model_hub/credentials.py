import ctypes
import os
from ctypes import POINTER, Structure, byref, c_char, c_int, c_uint, c_void_p
from ctypes.wintypes import LPCWSTR
from typing import Any, Literal


CREDENTIAL_TYPE_GENERIC = 1
CREDENTIAL_PERSIST_LOCAL_MACHINE = 2
CIVITAI_CREDENTIAL_TARGET = "FisaliaImageStudio:Civitai"


class FILETIME(Structure):
    _fields_ = [
        ("dwLowDateTime", c_uint),
        ("dwHighDateTime", c_uint),
    ]


class CREDENTIALW(Structure):
    _fields_ = [
        ("Flags", c_uint),
        ("Type", c_uint),
        ("TargetName", LPCWSTR),
        ("Comment", LPCWSTR),
        ("LastWritten", FILETIME),
        ("CredentialBlobSize", c_uint),
        ("CredentialBlob", POINTER(c_char)),
        ("Persist", c_uint),
        ("AttributeCount", c_uint),
        ("Attributes", c_void_p),
        ("TargetAlias", LPCWSTR),
        ("UserName", LPCWSTR),
    ]


class CredentialStoreUnavailableError(RuntimeError):
    pass


def _advapi32() -> Any:
    if os.name != "nt":
        raise CredentialStoreUnavailableError(
            "OS credential storage is unavailable outside Windows."
        )
    return ctypes.WinDLL("Advapi32.dll", use_last_error=True)


def _read_credential_manager_key() -> str | None:
    advapi32 = _advapi32()
    cred_pointer = POINTER(CREDENTIALW)()
    advapi32.CredReadW.argtypes = [LPCWSTR, c_uint, c_uint, POINTER(POINTER(CREDENTIALW))]
    advapi32.CredReadW.restype = c_int
    if not advapi32.CredReadW(CIVITAI_CREDENTIAL_TARGET, CREDENTIAL_TYPE_GENERIC, 0, byref(cred_pointer)):
        return None
    try:
        credential = cred_pointer.contents
        size = credential.CredentialBlobSize
        if size <= 0 or not credential.CredentialBlob:
            return None
        value = ctypes.string_at(credential.CredentialBlob, size).decode("utf-16-le")
        return value.strip() or None
    finally:
        advapi32.CredFree.argtypes = [c_void_p]
        advapi32.CredFree.restype = None
        advapi32.CredFree(cred_pointer)


def get_civitai_key() -> str | None:
    try:
        stored_key = _read_credential_manager_key()
    except CredentialStoreUnavailableError:
        stored_key = None
    if stored_key:
        return stored_key
    environment_key = os.environ.get("CIVITAI_API_KEY")
    return environment_key.strip() or None if environment_key else None


def set_civitai_key(key: str) -> None:
    key = key.strip()
    if not key:
        raise ValueError("Civitai API key cannot be empty.")
    advapi32 = _advapi32()
    blob = (key.encode("utf-16-le"))
    buffer = ctypes.create_string_buffer(blob)
    credential = CREDENTIALW(
        Flags=0,
        Type=CREDENTIAL_TYPE_GENERIC,
        TargetName=CIVITAI_CREDENTIAL_TARGET,
        Comment="FisaImage Generator Civitai API key",
        LastWritten=FILETIME(),
        CredentialBlobSize=len(blob),
        CredentialBlob=ctypes.cast(buffer, POINTER(c_char)),
        Persist=CREDENTIAL_PERSIST_LOCAL_MACHINE,
        AttributeCount=0,
        Attributes=None,
        TargetAlias=None,
        UserName="Fisalia",
    )
    advapi32.CredWriteW.argtypes = [POINTER(CREDENTIALW), c_uint]
    advapi32.CredWriteW.restype = c_int
    if not advapi32.CredWriteW(byref(credential), 0):
        error = ctypes.get_last_error()
        raise CredentialStoreUnavailableError(
            f"Windows could not store the Civitai API key (error {error})."
        )


def clear_civitai_key() -> None:
    advapi32 = _advapi32()
    advapi32.CredDeleteW.argtypes = [LPCWSTR, c_uint, c_uint]
    advapi32.CredDeleteW.restype = c_int
    if not advapi32.CredDeleteW(CIVITAI_CREDENTIAL_TARGET, CREDENTIAL_TYPE_GENERIC, 0):
        error = ctypes.get_last_error()
        if error != 1168:  # ERROR_NOT_FOUND: an absent saved key is already cleared.
            raise CredentialStoreUnavailableError(
                f"Windows could not remove the Civitai API key (error {error})."
            )
    os.environ.pop("CIVITAI_API_KEY", None)


def civitai_credential_status() -> dict[str, object]:
    environment_key = os.environ.get("CIVITAI_API_KEY")
    try:
        stored_key = _read_credential_manager_key()
    except CredentialStoreUnavailableError:
        stored_key = None
    key = stored_key or (environment_key.strip() if environment_key else None)
    if stored_key:
        source = "credential_manager"
    elif key:
        source: Literal["environment", "credential_manager", "none"] = "environment"
    else:
        source = "none"
    if not key:
        return {"configured": False, "source": source, "masked": None}
    visible = key[-4:]
    return {
        "configured": True,
        "source": source,
        "masked": f"••••••••••••{visible}",
    }
