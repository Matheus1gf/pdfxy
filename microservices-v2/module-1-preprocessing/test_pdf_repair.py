#!/usr/bin/env python3
"""
Script de teste para o sistema de reparo de PDFs corrompidos
"""

import sys
import os
import logging
from pathlib import Path
import json
from datetime import datetime

# Adicionar o diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pdf_repairer import PDFRepairer, repair_pdf

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_test_corrupted_pdf():
    """Cria um PDF de teste com problemas simulados"""
    try:
        import fitz
        
        # Criar PDF de teste
        doc = fitz.open()
        page = doc.new_page()
        
        # Adicionar conteúdo
        page.insert_text((100, 100), "PDF de Teste para Reparo", fontsize=20)
        page.insert_text((100, 150), "Este é um PDF criado para testar o sistema de reparo.", fontsize=12)
        page.insert_text((100, 200), "Página 1", fontsize=14)
        
        # Adicionar segunda página
        page2 = doc.new_page()
        page2.insert_text((100, 100), "Página 2", fontsize=14)
        page2.insert_text((100, 150), "Conteúdo da segunda página", fontsize=12)
        
        # Salvar PDF normal
        normal_path = "test_output/test_normal.pdf"
        doc.save(normal_path)
        doc.close()
        
        # Criar versão "corrompida" removendo EOF
        with open(normal_path, 'rb') as f:
            content = f.read()
        
        # Remover EOF para simular corrupção
        corrupted_content = content.replace(b'%%EOF', b'')
        
        corrupted_path = "test_output/test_corrupted.pdf"
        with open(corrupted_path, 'wb') as f:
            f.write(corrupted_content)
        
        print(f"✅ PDFs de teste criados:")
        print(f"   Normal: {normal_path}")
        print(f"   Corrompido: {corrupted_path}")
        
        return normal_path, corrupted_path
        
    except Exception as e:
        print(f"❌ Erro ao criar PDFs de teste: {e}")
        return None, None

def test_corruption_detection():
    """Testa a detecção de corrupção"""
    
    print("\n🔍 TESTE DE DETECÇÃO DE CORRUPÇÃO")
    print("=" * 40)
    
    # Criar PDFs de teste
    normal_path, corrupted_path = create_test_corrupted_pdf()
    
    if not normal_path or not corrupted_path:
        print("❌ Não foi possível criar PDFs de teste")
        return False
    
    repairer = PDFRepairer()
    
    # Testar PDF normal
    print(f"\n📄 Testando PDF normal: {Path(normal_path).name}")
    print("-" * 30)
    
    try:
        report = repairer.detect_corruption(normal_path)
        
        print(f"✅ Análise concluída!")
        print(f"   Corrompido: {report['is_corrupted']}")
        print(f"   Severidade: {report['severity']}")
        print(f"   Reparável: {report['repairable']}")
        print(f"   Problemas encontrados: {len(report['issues_found'])}")
        
        if report['issues_found']:
            for issue in report['issues_found']:
                print(f"     - {issue}")
        
    except Exception as e:
        print(f"❌ Erro na análise: {e}")
    
    # Testar PDF corrompido
    print(f"\n📄 Testando PDF corrompido: {Path(corrupted_path).name}")
    print("-" * 35)
    
    try:
        report = repairer.detect_corruption(corrupted_path)
        
        print(f"✅ Análise concluída!")
        print(f"   Corrompido: {report['is_corrupted']}")
        print(f"   Severidade: {report['severity']}")
        print(f"   Reparável: {report['repairable']}")
        print(f"   Tipos de corrupção: {', '.join(report['corruption_types'])}")
        print(f"   Problemas encontrados: {len(report['issues_found'])}")
        
        for issue in report['issues_found']:
            print(f"     - {issue}")
        
        if report['recommendations']:
            print(f"   Recomendações:")
            for rec in report['recommendations']:
                print(f"     - {rec}")
        
    except Exception as e:
        print(f"❌ Erro na análise: {e}")
    
    return True

def test_pdf_repair():
    """Testa o reparo de PDFs"""
    
    print("\n🔧 TESTE DE REPARO DE PDFs")
    print("=" * 30)
    
    # Verificar se existem arquivos de exemplo
    example_files = []
    
    examples_dir = Path("../../exemplos")
    if examples_dir.exists():
        pdf_files = list(examples_dir.glob("*.pdf"))
        if pdf_files:
            example_files.extend(pdf_files[:2])  # Pegar os primeiros 2 PDFs
    
    # Adicionar PDF corrompido de teste
    test_corrupted = Path("test_output/test_corrupted.pdf")
    if test_corrupted.exists():
        example_files.append(test_corrupted)
    
    if not example_files:
        print("❌ Nenhum arquivo PDF encontrado para teste")
        return False
    
    print(f"📁 Encontrados {len(example_files)} PDFs para teste:")
    for file in example_files:
        print(f"   - {file.name}")
    
    print("\n📄 Iniciando testes de reparo...")
    
    # Criar diretório de saída
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)
    
    results = []
    
    for i, file_path in enumerate(example_files):
        print(f"\n📄 Teste {i+1}/{len(example_files)}: {file_path.name}")
        print("-" * 40)
        
        try:
            # Testar reparo
            start_time = datetime.now()
            
            # Gerar nome do arquivo de saída
            output_filename = f"{file_path.stem}_repaired{file_path.suffix}"
            output_path = output_dir / output_filename
            
            result = repair_pdf(str(file_path), str(output_path))
            
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds()
            
            if result["success"]:
                print(f"✅ Sucesso!")
                print(f"   Métodos de reparo: {', '.join(result['repair_methods'])}")
                print(f"   Problemas corrigidos: {', '.join(result['issues_fixed'])}")
                print(f"   Páginas reparadas: {result['pages_repaired']}")
                print(f"   Arquivo original: {result['file_size_original']:,} bytes")
                print(f"   Arquivo reparado: {result['file_size_repaired']:,} bytes")
                
                # Mostrar relatório de corrupção
                if 'corruption_report' in result:
                    report = result['corruption_report']
                    print(f"   Severidade: {report['severity']}")
                    print(f"   Tipos de corrupção: {', '.join(report['corruption_types'])}")
                
                # Mostrar resumo do reparo
                if 'repair_summary' in result:
                    summary = result['repair_summary']
                    print(f"   Resumo:")
                    print(f"     Severidade: {summary['corruption_severity']}")
                    print(f"     Métodos usados: {', '.join(summary['repair_methods_used'])}")
                
                print(f"   ⏱️  Tempo de processamento: {processing_time:.2f}s")
                
                # Salvar resultado
                clean_result = {
                    "file_name": file_path.name,
                    "processing_time": processing_time,
                    "success": result["success"],
                    "repair_methods": result["repair_methods"],
                    "issues_fixed": result["issues_fixed"],
                    "pages_repaired": result["pages_repaired"],
                    "file_size_original": result["file_size_original"],
                    "file_size_repaired": result["file_size_repaired"],
                    "corruption_severity": result.get('corruption_report', {}).get('severity', 'unknown')
                }
                
                results.append(clean_result)
                
            else:
                print(f"❌ Falha: {result.get('error', 'Erro desconhecido')}")
                results.append({
                    "file_name": file_path.name,
                    "success": False,
                    "error": result.get('error', 'Erro desconhecido'),
                    "processing_time": processing_time
                })
                
        except Exception as e:
            print(f"❌ Erro inesperado: {e}")
            results.append({
                "file_name": file_path.name,
                "success": False,
                "error": str(e),
                "processing_time": 0
            })
    
    # Salvar resultados
    results_file = output_dir / "pdf_repair_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Estatísticas finais
    print("\n📊 ESTATÍSTICAS FINAIS")
    print("=" * 25)
    
    successful_tests = sum(1 for r in results if r.get("success", False))
    total_tests = len(results)
    
    print(f"✅ Testes bem-sucedidos: {successful_tests}/{total_tests}")
    print(f"❌ Testes falharam: {total_tests - successful_tests}/{total_tests}")
    
    if successful_tests > 0:
        avg_time = sum(r.get("processing_time", 0) for r in results) / len(results)
        print(f"⏱️  Tempo médio de processamento: {avg_time:.2f}s")
        
        # Contar métodos de reparo usados
        all_methods = []
        for r in results:
            if r.get("success", False):
                all_methods.extend(r.get("repair_methods", []))
        
        if all_methods:
            from collections import Counter
            methods_count = Counter(all_methods)
            print(f"🔧 Métodos de reparo usados:")
            for method, count in methods_count.items():
                print(f"   {method}: {count} vezes")
        
        # Estatísticas de severidade
        severities = [r.get("corruption_severity", "unknown") for r in results if r.get("success", False)]
        if severities:
            from collections import Counter
            severity_count = Counter(severities)
            print(f"📊 Severidade de corrupção:")
            for severity, count in severity_count.items():
                print(f"   {severity}: {count} arquivos")
    
    print(f"\n📁 Resultados salvos em: {results_file}")
    
    return successful_tests > 0

def test_batch_repair():
    """Testa reparo em lote"""
    
    print("\n📁 TESTE DE REPARO EM LOTE")
    print("=" * 30)
    
    # Verificar se existem arquivos de exemplo
    example_files = []
    
    examples_dir = Path("../../exemplos")
    if examples_dir.exists():
        pdf_files = list(examples_dir.glob("*.pdf"))
        if pdf_files:
            example_files.extend(pdf_files[:2])  # Pegar os primeiros 2 PDFs
    
    # Adicionar PDF corrompido de teste
    test_corrupted = Path("test_output/test_corrupted.pdf")
    if test_corrupted.exists():
        example_files.append(test_corrupted)
    
    if not example_files:
        print("❌ Nenhum arquivo PDF encontrado")
        return False
    
    repairer = PDFRepairer()
    output_dir = Path("test_output/batch_repair")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 Processando {len(example_files)} arquivos em lote...")
    
    try:
        start_time = datetime.now()
        
        result = repairer.batch_repair(
            [str(f) for f in example_files],
            str(output_dir)
        )
        
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        if result["success"]:
            print(f"✅ Reparo em lote concluído!")
            print(f"   Arquivos processados: {result['total_files']}")
            print(f"   Sucessos: {result['successful']}")
            print(f"   Falhas: {result['failed']}")
            print(f"   Tempo total: {processing_time:.2f}s")
            print(f"   Tempo médio por arquivo: {processing_time/result['total_files']:.2f}s")
            print(f"   Diretório de saída: {result['output_directory']}")
            
            # Mostrar resultados individuais
            for i, file_result in enumerate(result['results']):
                if file_result['success']:
                    print(f"   📄 {Path(example_files[i]).name}: ✅ Reparado")
                else:
                    print(f"   📄 {Path(example_files[i]).name}: ❌ {file_result.get('error', 'Erro')}")
        else:
            print(f"❌ Falha no reparo em lote: {result.get('error', 'Erro desconhecido')}")
            
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")

if __name__ == "__main__":
    print("🚀 Iniciando testes do sistema de reparo de PDFs...")
    
    # Criar diretório de saída
    os.makedirs("test_output", exist_ok=True)
    
    # Executar testes
    success1 = test_corruption_detection()
    
    if success1:
        success2 = test_pdf_repair()
        
        if success2:
            test_batch_repair()
            print("\n✅ Todos os testes concluídos!")
        else:
            print("\n❌ Testes de reparo falharam. Verifique os logs acima.")
            sys.exit(1)
    else:
        print("\n❌ Testes de detecção falharam. Verifique os logs acima.")
        sys.exit(1)
