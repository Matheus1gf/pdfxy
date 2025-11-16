"""
Sistema de Backup e Recovery para PDFXY V2
Backup automatizado de dados e modelos
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
import subprocess
import json
import shutil

logger = logging.getLogger(__name__)

class BackupRecovery:
    """Sistema de backup e recovery"""
    
    def __init__(self, backup_dir: str = "./backups"):
        self.backup_dir = Path(backup_dir)
        self.backup_dir.mkdir(exist_ok=True)
    
    def backup_postgresql(self, db_name: str = "pdfxy",
                         db_user: str = "pdfxy",
                         db_password: str = "pdfxy123",
                         db_host: str = "localhost",
                         db_port: int = 5432) -> Dict[str, Any]:
        """Backup do PostgreSQL"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_file = self.backup_dir / f"postgres_{db_name}_{timestamp}.sql"
            
            # Executar pg_dump
            cmd = [
                "pg_dump",
                f"-h {db_host}",
                f"-p {db_port}",
                f"-U {db_user}",
                f"-d {db_name}",
                "-F", "c",  # Formato custom
                "-f", str(backup_file)
            ]
            
            env = {"PGPASSWORD": db_password}
            result = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                backup_size = backup_file.stat().st_size / (1024 * 1024)  # MB
                
                logger.info(f"✅ Backup PostgreSQL criado: {backup_file} ({backup_size:.2f} MB)")
                
                return {
                    "success": True,
                    "backup_file": str(backup_file),
                    "size_mb": backup_size,
                    "timestamp": timestamp
                }
            else:
                raise Exception(f"Erro no pg_dump: {result.stderr}")
                
        except Exception as e:
            logger.error(f"❌ Erro no backup PostgreSQL: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def backup_redis(self, redis_host: str = "localhost",
                    redis_port: int = 6379) -> Dict[str, Any]:
        """Backup do Redis"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_file = self.backup_dir / f"redis_{timestamp}.rdb"
            
            # Executar redis-cli SAVE
            cmd = [
                "redis-cli",
                "-h", redis_host,
                "-p", str(redis_port),
                "SAVE"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                # Copiar dump.rdb
                redis_dump = Path("/var/lib/redis/dump.rdb")
                if redis_dump.exists():
                    shutil.copy(redis_dump, backup_file)
                    backup_size = backup_file.stat().st_size / (1024 * 1024)  # MB
                    
                    logger.info(f"✅ Backup Redis criado: {backup_file} ({backup_size:.2f} MB)")
                    
                    return {
                        "success": True,
                        "backup_file": str(backup_file),
                        "size_mb": backup_size,
                        "timestamp": timestamp
                    }
            
            return {
                "success": False,
                "error": "Redis dump não encontrado"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no backup Redis: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def backup_models(self, models_dir: str = "./models") -> Dict[str, Any]:
        """Backup de modelos"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_file = self.backup_dir / f"models_{timestamp}.tar.gz"
            
            models_path = Path(models_dir)
            
            if not models_path.exists():
                return {
                    "success": False,
                    "error": "Diretório de modelos não encontrado"
                }
            
            # Criar arquivo tar.gz
            shutil.make_archive(
                str(backup_file).replace(".tar.gz", ""),
                "gztar",
                models_path
            )
            
            backup_size = backup_file.stat().st_size / (1024 * 1024)  # MB
            
            logger.info(f"✅ Backup de modelos criado: {backup_file} ({backup_size:.2f} MB)")
            
            return {
                "success": True,
                "backup_file": str(backup_file),
                "size_mb": backup_size,
                "timestamp": timestamp
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no backup de modelos: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def backup_complete(self) -> Dict[str, Any]:
        """Backup completo do sistema"""
        try:
            logger.info("🚀 Iniciando backup completo")
            
            results = {
                "postgresql": self.backup_postgresql(),
                "redis": self.backup_redis(),
                "models": self.backup_models()
            }
            
            # Criar manifest
            manifest = {
                "timestamp": datetime.now().isoformat(),
                "backups": results,
                "success": all(r.get("success", False) for r in results.values())
            }
            
            manifest_file = self.backup_dir / f"manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            manifest_file.write_text(json.dumps(manifest, indent=2))
            
            logger.info("✅ Backup completo finalizado")
            
            return manifest
            
        except Exception as e:
            logger.error(f"❌ Erro no backup completo: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def restore_postgresql(self, backup_file: str,
                          db_name: str = "pdfxy",
                          db_user: str = "pdfxy",
                          db_password: str = "pdfxy123",
                          db_host: str = "localhost",
                          db_port: int = 5432) -> Dict[str, Any]:
        """Restaura backup do PostgreSQL"""
        try:
            backup_path = Path(backup_file)
            
            if not backup_path.exists():
                return {
                    "success": False,
                    "error": "Arquivo de backup não encontrado"
                }
            
            # Executar pg_restore
            cmd = [
                "pg_restore",
                f"-h {db_host}",
                f"-p {db_port}",
                f"-U {db_user}",
                f"-d {db_name}",
                "-c",  # Clean before restore
                str(backup_path)
            ]
            
            env = {"PGPASSWORD": db_password}
            result = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                logger.info(f"✅ Restore PostgreSQL concluído: {backup_file}")
                return {
                    "success": True,
                    "backup_file": backup_file
                }
            else:
                raise Exception(f"Erro no pg_restore: {result.stderr}")
                
        except Exception as e:
            logger.error(f"❌ Erro no restore PostgreSQL: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def list_backups(self) -> Dict[str, Any]:
        """Lista backups disponíveis"""
        try:
            backups = {
                "postgresql": [],
                "redis": [],
                "models": [],
                "manifests": []
            }
            
            for file in self.backup_dir.glob("*.sql"):
                backups["postgresql"].append({
                    "file": str(file.name),
                    "size_mb": file.stat().st_size / (1024 * 1024),
                    "modified": datetime.fromtimestamp(file.stat().st_mtime).isoformat()
                })
            
            for file in self.backup_dir.glob("*.rdb"):
                backups["redis"].append({
                    "file": str(file.name),
                    "size_mb": file.stat().st_size / (1024 * 1024),
                    "modified": datetime.fromtimestamp(file.stat().st_mtime).isoformat()
                })
            
            for file in self.backup_dir.glob("models_*.tar.gz"):
                backups["models"].append({
                    "file": str(file.name),
                    "size_mb": file.stat().st_size / (1024 * 1024),
                    "modified": datetime.fromtimestamp(file.stat().st_mtime).isoformat()
                })
            
            for file in self.backup_dir.glob("manifest_*.json"):
                backups["manifests"].append({
                    "file": str(file.name),
                    "modified": datetime.fromtimestamp(file.stat().st_mtime).isoformat()
                })
            
            return {
                "success": True,
                "backups": backups,
                "total_backups": sum(len(v) for v in backups.values())
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao listar backups: {e}")
            return {
                "success": False,
                "error": str(e)
            }

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando sistema de backup...")
    
    backup = BackupRecovery()
    print(f"✅ Sistema de backup inicializado: {backup.backup_dir}")
    
    # Listar backups
    backups = backup.list_backups()
    print(f"✅ Listagem de backups: {backups.get('total_backups', 0)} backups encontrados")
