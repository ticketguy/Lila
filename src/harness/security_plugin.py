"""Optional standalone Security & Intelligence composition owned by Harness."""
from pathlib import Path
import os


def attach_optional_security(engine,registry,*,workspace_path: Path):
    flag=os.environ.get('LILA_SECURITY_PLUGIN_ENABLED','auto').strip().lower()
    if flag in {'0','false','off','no'}:
        return None
    try:
        from security_intel import attach_security_intel_plugin
        from security_intel.configuration import configured_provider
    except ModuleNotFoundError as exc:
        if exc.name!='security_intel' or flag in {'1','true','on','yes'}:
            raise
        return None
    provider=configured_provider(os.environ.get('LILA_SECURITY_CONFIG') or None, workspace_db_path=workspace_path)
    try:
        attach_security_intel_plugin(engine,tool_registry=registry,provider=provider)
    except BaseException:
        provider.close()
        raise
    return provider
