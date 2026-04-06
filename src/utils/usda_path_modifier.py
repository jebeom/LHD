import re
from pathlib import Path
from typing import Dict, List, Optional
import tempfile
import shutil

class UsdaPathModifier: 
    def __init__(self, project_root: Path, modify_in_place: bool = True):
        self.project_root = Path(project_root).resolve()
        self.modify_in_place = modify_in_place
        self.temp_dir = Path(tempfile.mkdtemp(prefix="usda_modified_")) if not modify_in_place else None
        self._modified_files: Dict[str, Path] = {}
        self._backup_dir: Optional[Path] = None
        
    def modify_usda_file(
        self, 
        original_usda_path: Path,
        path_replacements: Optional[Dict[str, str]] = None,
        create_backup: bool = True
    ) -> Path:
        cache_key = self._get_cache_key(original_usda_path)
        if cache_key in self._modified_files:
            return self._modified_files[cache_key]

        with open(original_usda_path, 'r', encoding='utf-8') as f:
            content = f.read()

        if not self._needs_modification(content):
            print(f"[UsdaPathModifier] File already has correct paths: {original_usda_path.name}")
            self._modified_files[cache_key] = original_usda_path
            return original_usda_path

        if path_replacements is None:
            path_replacements = self._generate_default_replacements()
        
        modified_content = self._replace_paths(content, path_replacements)

        if self.modify_in_place:
            if create_backup:
                self._create_backup(original_usda_path, content)

            with open(original_usda_path, 'w', encoding='utf-8') as f:
                f.write(modified_content)
            
            output_path = original_usda_path
        else:
            temp_file_path = self.temp_dir / original_usda_path.name
            with open(temp_file_path, 'w', encoding='utf-8') as f:
                f.write(modified_content)
            
            output_path = temp_file_path

        self._modified_files[cache_key] = output_path
        
        return output_path
    
    def _create_backup(self, file_path: Path, content: str):
        if self._backup_dir is None:
            self._backup_dir = file_path.parent / ".usda_backups"
            self._backup_dir.mkdir(exist_ok=True)
        
        backup_path = self._backup_dir / f"{file_path.stem}_backup{file_path.suffix}"

        if not backup_path.exists():
            with open(backup_path, 'w', encoding='utf-8') as f:
                f.write(content)
    
    def restore_from_backup(self, usda_file: Path) -> bool:
        backup_dir = usda_file.parent / ".usda_backups"
        backup_path = backup_dir / f"{usda_file.stem}_backup{usda_file.suffix}"
        
        if not backup_path.exists():
            return False
        
        try:
            shutil.copy2(backup_path, usda_file)
            return True
        except Exception as e:
            return False
    
    def _get_cache_key(self, file_path: Path) -> str:
        stat = file_path.stat()
        return f"{file_path}_{stat.st_mtime}_{stat.st_size}"
    
    def _needs_modification(self, content: str) -> bool:
        hardcoded_patterns = [
            r'/home/isaac/IsaacLab/',
            r'/home/\w+/IsaacLab/',
        ]
        project_root_str = str(self.project_root)
        if project_root_str in content:
            for pattern in hardcoded_patterns:
                if re.search(pattern, content):
                    return True
            return False

        for pattern in hardcoded_patterns:
            if re.search(pattern, content):
                return True

        return False
    
    def _generate_default_replacements(self) -> Dict[str, str]:
        replacements = {}

        hardcoded_patterns = [
            "/home/isaac/IsaacLab",
            "/home/isaac/isaaclab",
        ]
        common_users = ["isaac", "user", "admin", "ubuntu"]
        for user in common_users:
            hardcoded_patterns.append(f"/home/{user}/IsaacLab")
            hardcoded_patterns.append(f"/home/{user}/isaaclab")
        
        for pattern in hardcoded_patterns:
            replacements[pattern] = str(self.project_root)
        
        return replacements
    
    def _replace_paths(self, content: str, replacements: Dict[str, str]) -> str:
        modified_content = content
        sorted_replacements = sorted(
            replacements.items(), 
            key=lambda x: len(x[0]), 
            reverse=True
        )
        
        for old_path, new_path in sorted_replacements:
            if old_path in modified_content:
                modified_content = modified_content.replace(old_path, new_path)
        
        return modified_content
    
    def verify_paths_exist(self, usda_path: Path, skip_omniverse: bool = True) -> Dict[str, bool]:
        with open(usda_path, 'r', encoding='utf-8') as f:
            content = f.read()

        asset_pattern = r'asset\s+[\w:]+\s*=\s*@([^@]+)@'
        matches = re.findall(asset_pattern, content)

        mdl_pattern = r'uniform asset info:mdl:sourceAsset\s*=\s*@([^@]+)@'
        matches.extend(re.findall(mdl_pattern, content))
        
        verification_results = {}
        for asset_path in matches:
            if skip_omniverse and asset_path.startswith('omniverse://'):
                continue
            
            path_obj = Path(asset_path)
            exists = path_obj.exists()
            verification_results[asset_path] = exists
        
        return verification_results
    
    def cleanup(self):
        if self.temp_dir and self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir)
            except Exception as e:
                pass
        self._modified_files.clear()
    
    def __del__(self):
        try:
            if not self.modify_in_place:
                self.cleanup()
        except:
            pass

def create_portable_usda_config(
    prim_path: str,
    original_usda_path: Path,
    modifier: UsdaPathModifier,
    scale: tuple = (1.0, 1.0, 1.0),
    init_pos: tuple = (0.0, 0.0, 0.0),
    custom_replacements: Optional[Dict[str, str]] = None,
    verify_assets: bool = False,
    create_backup: bool = True
):
    from omni.isaac.lab.assets import AssetBaseCfg
    import omni.isaac.lab.sim as sim_utils
    
    modified_usda_path = modifier.modify_usda_file(
        original_usda_path, 
        custom_replacements,
        create_backup=create_backup
    )

    if verify_assets:
        results = modifier.verify_paths_exist(modified_usda_path, skip_omniverse=True)
        missing = [p for p, exists in results.items() if not exists]
        if missing:
            print(f"[UsdaPathModifier] WARNING: {len(missing)} missing asset(s) in {original_usda_path.name}")
            for path in missing:
                print(f"  - {path}")
    
    # Create and return the config
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(modified_usda_path),
            scale=scale
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=init_pos)
    )


def batch_modify_usda_files(
    usda_files: List[Path],
    project_root: Path,
    modify_in_place: bool = True,
    create_backups: bool = True,
    verify: bool = True
) -> Dict[Path, Path]:
    modifier = UsdaPathModifier(project_root, modify_in_place=modify_in_place)
    results = {}
    
    for usda_file in usda_files:
        try:
            modified_path = modifier.modify_usda_file(usda_file, create_backup=create_backups)
            results[usda_file] = modified_path
            
            if verify:
                verification = modifier.verify_paths_exist(modified_path, skip_omniverse=True)
                missing = sum(1 for exists in verification.values() if not exists)
                if missing > 0:
                    print(f"[UsdaPathModifier] WARNING:  {usda_file.name}: {missing} missing assets")
        except Exception as e:
            print(f"[UsdaPathModifier] Error: {usda_file.name}: {e}")
    
    return results


def restore_all_backups(usda_dir: Path) -> int:
    backup_dir = usda_dir / ".usda_backups"
    if not backup_dir.exists():
        return 0
    
    restored_count = 0
    for backup_file in backup_dir.glob("*_backup.usda"):
        original_name = backup_file.name.replace("_backup", "")
        original_path = usda_dir / original_name
        
        try:
            shutil.copy2(backup_file, original_path)
            restored_count += 1
        except Exception as e:
            print(f"[UsdaPathModifier] Error restoring {original_name}: {e}")
    
    return restored_count