import io
import os
from urllib.parse import urlencode
import requests
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

SCOPES = [
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/userinfo.email",
    "openid"
]


def get_auth_url(client_id, redirect_uri):
    """Build the Google OAuth 2.0 sign-in URL for any new user."""
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "consent"
    }
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"


def exchange_code_for_credentials(code, client_id, client_secret, redirect_uri):
    """Exchange Google's OAuth callback code for Drive credentials and user email."""
    token_url = "https://oauth2.googleapis.com/token"
    payload = {
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code"
    }
    resp = requests.post(token_url, data=payload, timeout=30)
    resp.raise_for_status()
    token_data = resp.json()

    creds = Credentials(
        token=token_data["access_token"],
        refresh_token=token_data.get("refresh_token"),
        token_uri=token_url,
        client_id=client_id,
        client_secret=client_secret,
        scopes=SCOPES
    )

    # Fetch user's email address to isolate their session workspace
    user_email = "user@gmail.com"
    try:
        info = requests.get(
            "https://www.googleapis.com/oauth2/v2/userinfo",
            headers={"Authorization": f"Bearer {creds.token}"},
            timeout=15
        ).json()
        user_email = info.get("email", user_email)
    except Exception:
        pass

    return creds, user_email


def get_drive_service(creds):
    """Return an authenticated Google Drive API v3 service."""
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _find_or_create_folder(service, folder_name, parent_id=None, log_callback=None):
    """Find an existing folder in Drive or create it automatically."""
    q = f"name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    if parent_id:
        q += f" and '{parent_id}' in parents"

    res = service.files().list(q=q, spaces="drive", fields="files(id, name)").execute()
    files = res.get("files", [])
    if files:
        fid = files[0]["id"]
        if log_callback:
            log_callback(f"Found existing Google Drive folder: `{folder_name}`")
        return fid

    metadata = {
        "name": folder_name,
        "mimeType": "application/vnd.google-apps.folder"
    }
    if parent_id:
        metadata["parents"] = [parent_id]

    created = service.files().create(body=metadata, fields="id").execute()
    fid = created["id"]
    if log_callback:
        log_callback(f"Created new Google Drive folder: `{folder_name}`")
    return fid


def ensure_project_folders(service, log_callback=None):
    """Auto-create Telecom_AI_Platform_V2 and its 4 subfolders in the user's Google Drive."""
    root_id = _find_or_create_folder(service, "Telecom_AI_Platform_V2", None, log_callback)
    folders = {"root": root_id}
    for sub in ["raw_data", "database", "models", "outputs"]:
        folders[sub] = _find_or_create_folder(service, sub, root_id, log_callback)
    return folders


def upload_or_update_file(service, local_path, folder_id, drive_filename=None, log_callback=None):
    """Upload a local file to Google Drive, updating it in place if it already exists."""
    if not os.path.exists(local_path):
        return None

    fname = drive_filename or os.path.basename(local_path)
    q = f"name='{fname}' and '{folder_id}' in parents and trashed=false"
    res = service.files().list(q=q, spaces="drive", fields="files(id, name)").execute()
    existing = res.get("files", [])

    media = MediaFileUpload(local_path, resumable=True)
    if existing:
        file_id = existing[0]["id"]
        service.files().update(fileId=file_id, media_body=media).execute()
        if log_callback:
            log_callback(f"Updated `{fname}` in Google Drive.")
        return file_id
    else:
        metadata = {"name": fname, "parents": [folder_id]}
        created = service.files().create(body=metadata, media_body=media, fields="id").execute()
        if log_callback:
            log_callback(f"Uploaded `{fname}` to Google Drive.")
        return created["id"]


def download_file_if_exists(service, folder_id, drive_filename, local_path, log_callback=None):
    """Download a saved file from the user's Google Drive if it exists."""
    q = f"name='{drive_filename}' and '{folder_id}' in parents and trashed=false"
    res = service.files().list(q=q, spaces="drive", fields="files(id, name)").execute()
    files = res.get("files", [])
    if not files:
        return False

    file_id = files[0]["id"]
    request = service.files().get_media(fileId=file_id)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    with io.FileIO(local_path, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

    if log_callback:
        log_callback(f"Loaded `{drive_filename}` from your Google Drive.")
    return True


def list_folder_files(service, folder_id):
    """Return a list of files inside a Google Drive folder for visual display."""
    q = f"'{folder_id}' in parents and trashed=false"
    res = service.files().list(
        q=q, spaces="drive",
        fields="files(id, name, size, modifiedTime)",
        orderBy="modifiedTime desc"
    ).execute()
    return res.get("files", [])
