#!/usr/bin/env python3
"""
Script de teste para o sistema de validação de entrada
"""

import sys
import os
import logging
from pathlib import Path
import json
from datetime import datetime
import cv2
import numpy as np

# Adicionar o diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from input_validator import InputValidator, validate_input_file

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_test_files():
    """Cria arquivos de teste para validação"""
    try:
        # Criar diretório de teste
        test_dir = Path("test_output")
        test_dir.mkdir(exist_ok=True)
        
        # 1. Criar imagem válida
        valid_image = np.ones((800, 600, 3), dtype=np.uint8) * 255
        cv2.putText(valid_image, 'DOCUMENTO VALIDO', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
        cv2.imwrite("test_output/valid_image.png", valid_image)
        
        # 2. Criar imagem muito pequena
        small_image = np.ones((50, 50, 3), dtype=np.uint8) * 255
        cv2.imwrite("test_output/small_image.png", small_image)
        
        # 3. Criar imagem muito grande
        large_image = np.ones((15000, 15000, 3), dtype=np.uint8) * 255
        cv2.imwrite("test_output/large_image.png", large_image)
        
        # 4. Criar arquivo com extensão inválida
        with open("test_output/invalid_file.exe", "wb") as f:
            f.write(b"fake executable content")
        
        # 5. Criar arquivo muito pequeno
        with open("test_output/tiny_file.txt", "w") as f:
            f.write("a")
        
        print("✅ Arquivos de teste criados:")
        print("   - valid_image.png (imagem válida)")
        print("   - small_image.png (imagem muito pequena)")
        print("   - large_image.png (imagem muito grande)")
        print("   - invalid_file.exe (extensão inválida)")
        print("   - tiny_file.txt (arquivo muito pequeno)")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro ao criar arquivos de teste: {e}")
        return False

def test_individual_validations():
    """Testa validações individuais"""
    
    print("\n🔍 TESTE DE VALIDAÇÕES INDIVIDUAIS")
    print("=" * 40)
    
    validator = InputValidator()
    
    # Testar arquivo válido
    valid_file = "test_output/valid_image.png"
    if os.path.exists(valid_file):
        print(f"\n📄 Testando arquivo válido: {Path(valid_file).name}")
        print("-" * 35)
        
        # Testar formato
        format_result = validator.validate_file_format(valid_file)
        print(f"✅ Formato: {format_result['file_type']} - Válido: {format_result['is_valid']}")
        
        # Testar tamanho
        size_result = validator.validate_file_size(valid_file)
        print(f"✅ Tamanho: {size_result['file_size_mb']}MB - Válido: {size_result['is_valid']}")
        
        # Testar dimensões
        dims_result = validator.validate_image_dimensions(valid_file)
        print(f"✅ Dimensões: {dims_result['width']}x{dims_result['height']} - Válido: {dims_result['is_valid']}")
        
        # Testar qualidade
        quality_result = validator.validate_file_quality(valid_file)
        print(f"✅ Qualidade: {quality_result['quality_score']} - Válido: {quality_result['is_valid']}")
        
        # Testar segurança
        security_result = validator.validate_file_security(valid_file)
        print(f"✅ Segurança: {security_result['is_safe']} - Válido: {security_result['is_valid']}")
    
    # Testar arquivo inválido
    invalid_file = "test_output/invalid_file.exe"
    if os.path.exists(invalid_file):
        print(f"\n📄 Testando arquivo inválido: {Path(invalid_file).name}")
        print("-" * 40)
        
        format_result = validator.validate_file_format(invalid_file)
        print(f"❌ Formato: {format_result['file_type']} - Válido: {format_result['is_valid']}")
        if format_result['issues']:
            print(f"   Problemas: {', '.join(format_result['issues'])}")

def test_complete_validation():
    """Testa validação completa"""
    
    print("\n🔍 TESTE DE VALIDAÇÃO COMPLETA")
    print("=" * 35)
    
    # Lista de arquivos para testar
    test_files = [
        "test_output/valid_image.png",
        "test_output/small_image.png", 
        "test_output/large_image.png",
        "test_output/invalid_file.exe",
        "test_output/tiny_file.txt"
    ]
    
    results = []
    
    for file_path in test_files:
        if os.path.exists(file_path):
            print(f"\n📄 Validando: {Path(file_path).name}")
            print("-" * 30)
            
            try:
                result = validate_input_file(file_path)
                
                print(f"✅ Válido: {result['is_valid']}")
                print(f"📊 Score: {result['validation_score']}")
                print(f"📁 Tipo: {result['file_type']}")
                
                if result.get('issues'):
                    print(f"❌ Problemas ({len(result['issues'])}):")
                    for issue in result['issues'][:3]:  # Mostrar apenas os primeiros 3
                        print(f"   - {issue}")
                
                if result.get('recommendations'):
                    print(f"💡 Recomendações ({len(result['recommendations'])}):")
                    for rec in result['recommendations'][:3]:  # Mostrar apenas as primeiras 3
                        print(f"   - {rec}")
                
                # Salvar resultado limpo
                clean_result = {
                    "file_name": Path(file_path).name,
                    "is_valid": result["is_valid"],
                    "validation_score": result["validation_score"],
                    "file_type": result["file_type"],
                    "total_issues": len(result.get("issues", [])),
                    "total_recommendations": len(result.get("recommendations", [])),
                    "passed_checks": result["summary"]["passed_checks"],
                    "total_checks": result["summary"]["total_checks"]
                }
                
                results.append(clean_result)
                
            except Exception as e:
                print(f"❌ Erro na validação: {e}")
                results.append({
                    "file_name": Path(file_path).name,
                    "is_valid": False,
                    "error": str(e)
                })
    
    return results

def test_pdf_validation():
    """Testa validação de PDFs"""
    
    print("\n📄 TESTE DE VALIDAÇÃO DE PDFs")
    print("=" * 35)
    
    # Verificar se existem PDFs de exemplo
    example_files = []
    
    examples_dir = Path("../../exemplos")
    if examples_dir.exists():
        pdf_files = list(examples_dir.glob("*.pdf"))
        if pdf_files:
            example_files.extend(pdf_files[:2])  # Pegar os primeiros 2 PDFs
    
    if not example_files:
        print("❌ Nenhum arquivo PDF encontrado para teste")
        return []
    
    print(f"📁 Encontrados {len(example_files)} PDFs para teste:")
    for file in example_files:
        print(f"   - {file.name}")
    
    validator = InputValidator()
    results = []
    
    for file_path in example_files:
        print(f"\n📄 Validando PDF: {file_path.name}")
        print("-" * 30)
        
        try:
            # Validação completa
            result = validate_input_file(str(file_path))
            
            print(f"✅ Válido: {result['is_valid']}")
            print(f"📊 Score: {result['validation_score']}")
            print(f"📄 Páginas: {result['validations']['dimensions']['page_count']}")
            print(f"📊 Tipo PDF: {result['validations']['dimensions'].get('pdf_type', 'unknown')}")
            print(f"📝 Tem texto: {result['validations']['dimensions']['has_text']}")
            print(f"🖼️ Tem imagens: {result['validations']['dimensions']['has_images']}")
            print(f"📷 É digitalizado: {result['validations']['dimensions']['is_scanned']}")
            
            if result.get('issues'):
                print(f"❌ Problemas ({len(result['issues'])}):")
                for issue in result['issues'][:3]:
                    print(f"   - {issue}")
            
            if result.get('recommendations'):
                print(f"💡 Recomendações ({len(result['recommendations'])}):")
                for rec in result['recommendations'][:3]:
                    print(f"   - {rec}")
            
            # Salvar resultado limpo
            clean_result = {
                "file_name": file_path.name,
                "is_valid": result["is_valid"],
                "validation_score": result["validation_score"],
                "file_type": result["file_type"],
                "page_count": result["validations"]["dimensions"]["page_count"],
                "pdf_type": result["validations"]["dimensions"].get("pdf_type", "unknown"),
                "has_text": result["validations"]["dimensions"]["has_text"],
                "has_images": result["validations"]["dimensions"]["has_images"],
                "is_scanned": result["validations"]["dimensions"]["is_scanned"],
                "total_issues": len(result.get("issues", [])),
                "total_recommendations": len(result.get("recommendations", []))
            }
            
            results.append(clean_result)
            
        except Exception as e:
            print(f"❌ Erro na validação: {e}")
            results.append({
                "file_name": file_path.name,
                "is_valid": False,
                "error": str(e)
            })
    
    return results

def test_batch_validation():
    """Testa validação em lote"""
    
    print("\n📁 TESTE DE VALIDAÇÃO EM LOTE")
    print("=" * 35)
    
    # Lista de arquivos para validação em lote
    batch_files = []
    
    # Adicionar arquivos de teste
    test_files = [
        "test_output/valid_image.png",
        "test_output/small_image.png",
        "test_output/invalid_file.exe"
    ]
    
    for file_path in test_files:
        if os.path.exists(file_path):
            batch_files.append(file_path)
    
    # Adicionar PDFs de exemplo se existirem
    examples_dir = Path("../../exemplos")
    if examples_dir.exists():
        pdf_files = list(examples_dir.glob("*.pdf"))
        if pdf_files:
            batch_files.extend([str(f) for f in pdf_files[:2]])
    
    if not batch_files:
        print("❌ Nenhum arquivo encontrado para validação em lote")
        return
    
    validator = InputValidator()
    
    print(f"📁 Processando {len(batch_files)} arquivos em lote...")
    
    try:
        start_time = datetime.now()
        
        result = validator.batch_validate(batch_files)
        
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        if result["success"]:
            print(f"✅ Validação em lote concluída!")
            print(f"   Arquivos processados: {result['total_files']}")
            print(f"   Arquivos válidos: {result['valid_files']}")
            print(f"   Arquivos inválidos: {result['invalid_files']}")
            print(f"   Tempo total: {processing_time:.2f}s")
            print(f"   Tempo médio por arquivo: {processing_time/result['total_files']:.2f}s")
            
            # Mostrar resultados individuais
            for i, file_result in enumerate(result['results']):
                file_name = Path(batch_files[i]).name
                if file_result['is_valid']:
                    print(f"   📄 {file_name}: ✅ Válido (Score: {file_result['validation_score']})")
                else:
                    issues_count = len(file_result.get('issues', []))
                    print(f"   📄 {file_name}: ❌ Inválido ({issues_count} problemas)")
        else:
            print(f"❌ Falha na validação em lote: {result.get('error', 'Erro desconhecido')}")
            
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")

if __name__ == "__main__":
    print("🚀 Iniciando testes do sistema de validação de entrada...")
    
    # Criar diretório de saída
    os.makedirs("test_output", exist_ok=True)
    
    # Executar testes
    success1 = create_test_files()
    
    if success1:
        test_individual_validations()
        
        results1 = test_complete_validation()
        results2 = test_pdf_validation()
        
        test_batch_validation()
        
        # Salvar resultados
        all_results = {
            "test_files": results1,
            "pdf_files": results2,
            "timestamp": datetime.now().isoformat()
        }
        
        results_file = "test_output/input_validation_results.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        # Estatísticas finais
        print("\n📊 ESTATÍSTICAS FINAIS")
        print("=" * 25)
        
        total_files = len(results1) + len(results2)
        valid_files = sum(1 for r in results1 + results2 if r.get("is_valid", False))
        
        print(f"✅ Arquivos válidos: {valid_files}/{total_files}")
        print(f"❌ Arquivos inválidos: {total_files - valid_files}/{total_files}")
        
        if results2:
            pdf_valid = sum(1 for r in results2 if r.get("is_valid", False))
            print(f"📄 PDFs válidos: {pdf_valid}/{len(results2)}")
            
            scanned_pdfs = sum(1 for r in results2 if r.get("is_scanned", False))
            print(f"📷 PDFs digitalizados: {scanned_pdfs}/{len(results2)}")
        
        print(f"\n📁 Resultados salvos em: {results_file}")
        print("\n✅ Todos os testes concluídos!")
    else:
        print("\n❌ Testes falharam. Verifique os logs acima.")
        sys.exit(1)
