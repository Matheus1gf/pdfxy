#!/usr/bin/env python3
"""
Script de teste para o sistema de normalização de PDFs
"""

import sys
import os
import logging
from pathlib import Path
import json
from datetime import datetime

# Adicionar o diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pdf_normalizer import PDFNormalizer, normalize_pdf

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_pdf_normalization():
    """Testa o sistema de normalização de PDFs"""
    
    print("🧪 TESTE DO SISTEMA DE NORMALIZAÇÃO DE PDFs")
    print("=" * 50)
    
    # Verificar se existem arquivos de exemplo
    example_files = []
    
    # Procurar por PDFs na pasta exemplos
    examples_dir = Path("../../exemplos")
    if examples_dir.exists():
        pdf_files = list(examples_dir.glob("*.pdf"))
        if pdf_files:
            example_files.extend(pdf_files[:3])  # Pegar os primeiros 3 PDFs
    
    if not example_files:
        print("❌ Nenhum arquivo PDF encontrado na pasta exemplos/")
        print("   Crie alguns PDFs para testar")
        return False
    
    print(f"📁 Encontrados {len(example_files)} PDFs para teste:")
    for file in example_files:
        print(f"   - {file.name}")
    
    print("\n📄 Iniciando testes de normalização...")
    
    # Criar diretório de saída
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)
    
    results = []
    
    for i, file_path in enumerate(example_files):
        print(f"\n📄 Teste {i+1}/{len(example_files)}: {file_path.name}")
        print("-" * 40)
        
        try:
            # Testar normalização
            start_time = datetime.now()
            
            # Gerar nome do arquivo de saída
            output_filename = f"{file_path.stem}_normalized{file_path.suffix}"
            output_path = output_dir / output_filename
            
            result = normalize_pdf(str(file_path), str(output_path))
            
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds()
            
            if result["success"]:
                print(f"✅ Sucesso!")
                print(f"   Páginas processadas: {result['normalization_results']['pages_processed']}")
                print(f"   Páginas normalizadas: {result['normalization_results']['pages_normalized']}")
                print(f"   Problemas corrigidos: {', '.join(result['normalization_results']['issues_fixed'])}")
                print(f"   Mudança no tamanho: {result['size_change_percentage']}%")
                print(f"   Arquivo original: {result['file_size_original']:,} bytes")
                print(f"   Arquivo normalizado: {result['file_size_normalized']:,} bytes")
                
                # Mostrar configurações de normalização
                settings = result['normalization_settings']
                print(f"   Configurações:")
                print(f"     DPI alvo: {settings['target_dpi']}")
                print(f"     Formato alvo: {settings['target_format']}")
                print(f"     Espaço de cor: {settings['target_color_space']}")
                print(f"     Qualidade: {settings['compression_quality']}")
                print(f"     Margem: {settings['margin_size']}px")
                
                # Mostrar análise original
                analysis = result['original_analysis']
                print(f"   Análise original:")
                print(f"     Total de páginas: {analysis['total_pages']}")
                print(f"     Problemas encontrados: {', '.join(analysis.get('issues', []))}")
                print(f"     Espaços de cor: {set(analysis.get('color_spaces', []))}")
                
                print(f"   ⏱️  Tempo de processamento: {processing_time:.2f}s")
                
                # Salvar resultado
                clean_result = {
                    "file_name": file_path.name,
                    "processing_time": processing_time,
                    "success": result["success"],
                    "pages_processed": result["normalization_results"]["pages_processed"],
                    "pages_normalized": result["normalization_results"]["pages_normalized"],
                    "issues_fixed": result["normalization_results"]["issues_fixed"],
                    "size_change_percentage": result["size_change_percentage"],
                    "file_size_original": result["file_size_original"],
                    "file_size_normalized": result["file_size_normalized"],
                    "normalization_settings": result["normalization_settings"],
                    "original_issues": analysis.get("issues", [])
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
    results_file = output_dir / "pdf_normalization_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Estatísticas finais
    print("\n📊 ESTATÍSTICAS FINAIS")
    print("=" * 30)
    
    successful_tests = sum(1 for r in results if r.get("success", False))
    total_tests = len(results)
    
    print(f"✅ Testes bem-sucedidos: {successful_tests}/{total_tests}")
    print(f"❌ Testes falharam: {total_tests - successful_tests}/{total_tests}")
    
    if successful_tests > 0:
        avg_time = sum(r.get("processing_time", 0) for r in results) / len(results)
        print(f"⏱️  Tempo médio de processamento: {avg_time:.2f}s")
        
        # Contar problemas corrigidos
        all_issues_fixed = []
        for r in results:
            if r.get("success", False):
                all_issues_fixed.extend(r.get("issues_fixed", []))
        
        if all_issues_fixed:
            from collections import Counter
            issues_count = Counter(all_issues_fixed)
            print(f"🔧 Problemas corrigidos:")
            for issue, count in issues_count.items():
                print(f"   {issue}: {count} vezes")
        
        # Estatísticas de tamanho
        size_changes = [r.get("size_change_percentage", 0) for r in results if r.get("success", False)]
        if size_changes:
            avg_size_change = sum(size_changes) / len(size_changes)
            print(f"📊 Mudança média no tamanho: {avg_size_change:.1f}%")
    
    print(f"\n📁 Resultados salvos em: {results_file}")
    
    return successful_tests > 0

def test_pdf_structure_analysis():
    """Testa a análise de estrutura de PDFs"""
    
    print("\n🔬 TESTE DE ANÁLISE DE ESTRUTURA DE PDFs")
    print("=" * 45)
    
    # Verificar se existem arquivos de exemplo
    example_files = []
    
    examples_dir = Path("../../exemplos")
    if examples_dir.exists():
        pdf_files = list(examples_dir.glob("*.pdf"))
        if pdf_files:
            example_files.extend(pdf_files[:2])  # Pegar os primeiros 2 PDFs
    
    if not example_files:
        print("❌ Nenhum arquivo PDF encontrado")
        return False
    
    normalizer = PDFNormalizer()
    
    for i, file_path in enumerate(example_files):
        print(f"\n📄 Análise {i+1}/{len(example_files)}: {file_path.name}")
        print("-" * 35)
        
        try:
            analysis = normalizer.analyze_pdf_structure(str(file_path))
            
            if "error" not in analysis:
                print(f"✅ Análise concluída!")
                print(f"   Total de páginas: {analysis['total_pages']}")
                print(f"   Problemas encontrados: {', '.join(analysis.get('issues', []))}")
                print(f"   Espaços de cor: {set(analysis['color_spaces'])}")
                print(f"   Páginas com imagens: {sum(analysis['has_images'])}/{analysis['total_pages']}")
                print(f"   Páginas com texto: {sum(analysis['has_text'])}/{analysis['total_pages']}")
                
                # Mostrar tamanhos das páginas
                page_sizes = analysis['page_sizes']
                if len(set(str(size) for size in page_sizes)) > 1:
                    print(f"   ⚠️  Tamanhos inconsistentes: {len(set(str(size) for size in page_sizes))} diferentes")
                else:
                    print(f"   ✅ Tamanhos consistentes")
                
                # Mostrar rotações
                rotations = analysis['page_rotations']
                if any(r != 0 for r in rotations):
                    print(f"   ⚠️  Páginas rotacionadas: {sum(1 for r in rotations if r != 0)}")
                else:
                    print(f"   ✅ Sem rotações")
                
                # Mostrar metadados
                metadata = analysis['metadata']
                if metadata.get('title'):
                    print(f"   📋 Título: {metadata['title']}")
                if metadata.get('author'):
                    print(f"   👤 Autor: {metadata['author']}")
                
            else:
                print(f"❌ Erro na análise: {analysis['error']}")
                
        except Exception as e:
            print(f"❌ Erro inesperado: {e}")

def test_batch_normalization():
    """Testa normalização em lote"""
    
    print("\n📁 TESTE DE NORMALIZAÇÃO EM LOTE")
    print("=" * 35)
    
    # Verificar se existem arquivos de exemplo
    example_files = []
    
    examples_dir = Path("../../exemplos")
    if examples_dir.exists():
        pdf_files = list(examples_dir.glob("*.pdf"))
        if pdf_files:
            example_files.extend(pdf_files[:2])  # Pegar os primeiros 2 PDFs
    
    if not example_files:
        print("❌ Nenhum arquivo PDF encontrado")
        return False
    
    normalizer = PDFNormalizer()
    output_dir = Path("test_output/batch")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 Processando {len(example_files)} arquivos em lote...")
    
    try:
        start_time = datetime.now()
        
        result = normalizer.batch_normalize(
            [str(f) for f in example_files],
            str(output_dir),
            target_dpi=300,
            target_format="A4",
            target_color_space="RGB"
        )
        
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        if result["success"]:
            print(f"✅ Normalização em lote concluída!")
            print(f"   Arquivos processados: {result['total_files']}")
            print(f"   Sucessos: {result['successful']}")
            print(f"   Falhas: {result['failed']}")
            print(f"   Tempo total: {processing_time:.2f}s")
            print(f"   Tempo médio por arquivo: {processing_time/result['total_files']:.2f}s")
            print(f"   Diretório de saída: {result['output_directory']}")
            
            # Mostrar resultados individuais
            for i, file_result in enumerate(result['results']):
                if file_result['success']:
                    print(f"   📄 {Path(example_files[i]).name}: ✅ Normalizado")
                else:
                    print(f"   📄 {Path(example_files[i]).name}: ❌ {file_result.get('error', 'Erro')}")
        else:
            print(f"❌ Falha na normalização em lote: {result.get('error', 'Erro desconhecido')}")
            
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")

if __name__ == "__main__":
    print("🚀 Iniciando testes do sistema de normalização de PDFs...")
    
    # Criar diretório de saída
    os.makedirs("test_output", exist_ok=True)
    
    # Executar testes
    success = test_pdf_normalization()
    
    if success:
        test_pdf_structure_analysis()
        test_batch_normalization()
        print("\n✅ Todos os testes concluídos!")
    else:
        print("\n❌ Testes falharam. Verifique os logs acima.")
        sys.exit(1)
