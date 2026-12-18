"""Optional private-storage bootstrap; local use needs no secrets or network."""

import os

import streamlit as st

from paths import REPO_ROOT
from src.deployment_download import prepare_bundle


def prepare_assets():
    try:
        settings = dict(st.secrets.get("deployment", {}))
    except FileNotFoundError:
        settings = {}
    for key in ("repo_id", "revision", "token", "manifest_sha256"):
        environment = os.environ.get("CAR_ARTIFACT_" + key.upper())
        if environment is not None:
            settings[key] = environment
    if not settings:
        return
    required = {"repo_id", "revision", "token", "manifest_sha256"}
    if not required <= settings.keys() or not all(isinstance(settings[key], str) for key in required):
        st.error("إعدادات ملفات التطبيق غير مكتملة. يرجى مراجعة مسؤول الموقع.")
        st.stop()
    try:
        prepare_bundle(REPO_ROOT, **{key: settings[key] for key in required})
    except (OSError, ValueError, KeyError, TypeError):
        # Network exceptions can contain signed URLs. Keep them out of public UI/logs.
        st.error("تعذّر تجهيز ملفات التطبيق. يرجى التحقق من إعدادات التخزين الخاص وإعادة المحاولة.")
        st.stop()
