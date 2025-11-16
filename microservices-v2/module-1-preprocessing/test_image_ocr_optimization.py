#!/usr/bin/env python3
"""
Script de teste para o sistema de otimização de imagem para OCR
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

from image_ocr_optimizer import ImageOCROptimizer, optimize_image_for_ocr, optimize_pdf_for_ocr

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_test_image():
    """Cria uma imagem de teste para OCR"""
    try:
        # Criar imagem de teste com texto
        img = np.ones((400, 600, 3), dtype=np.uint8) * 255  # Fundo branco
        
        # Adicionar texto simulado
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Texto principal
        cv2.putText(img, 'DOCUMENTO DE TESTE', (50, 100), font, 1.5, (0, 0, 0), 2)
        cv2.putText(img, 'Nome: Joao Silva', (50, 150), font, 1, (0, 0, 0), 2)
        cv2.putText(img, 'CPF: 123.456.789-00', (50, 200), font, 1, (0, 0, 0), 2)
        cv2.putText(img, 'Data: 25/10/2025', (50, 250), font, 1, (0, 0, 0), 2)
        cv2.putText(img, 'Valor: R$ 1.500,00', (50, 300), font, 1, (0, 0, 0), 2)
        
        # Adicionar algumas linhas
        cv2.line(img, (50, 320), (550, 320), (0, 0, 0), 2)
        cv2.line(img, (50, 350), (550, 350), (0, 0, 0), 1)
        
        # Salvar imagem
        test_image_path = "test_output/test_image.png"
        cv2.imwrite(test_image_path, img)
        
        print(f"✅ Imagem de teste criada: {test_image_path}")
        return test_image_path
        
    except Exception as e:
        print(f"❌ Erro ao criar imagem de teste: {e}")
        return None

def test_image_analysis():
    """Testa a análise de imagem para OCR"""
    
    print("\n🔍 TESTE DE ANÁLISE DE IMAGEM PARA OCR")
    print("=" * 45)
    
    # Criar imagem de teste
    test_image_path = create_test_image()
    
    if not test_image_path:
        print("❌ Não foi possível criar imagem de teste")
        return False
    
    optimizer = ImageOCROptimizer()
    
    # Carregar imagem
    image = cv2.imread(test_image_path)
    
    if image is None:
        print("❌ Não foi possível carregar imagem de teste")
        return False
    
    print(f"📄 Analisando imagem: {Path(test_image_path).name}")
    print("-" * 35)
    
    try:
        analysis = optimizer.analyze_image_for_ocr(image)
        
        print(f"✅ Análise concluída!")
        print(f"   Resolução estimada: {analysis['resolution']:.1f} DPI")
        print(f"   Tamanho: {analysis['size']}")
        print(f"   Canais de cor: {analysis['color_channels']}")
        print(f"   É escala de cinza: {analysis['is_grayscale']}")
        print(f"   Score de contraste: {analysis.get('contrast_score', 0):.2f}")
        print(f"   Score de ruído: {analysis.get('noise_score', 0):.2f}")
        print(f"   Score de nitidez: {analysis.get('sharpness_score', 0):.2f}")
        print(f"   Score de prontidão OCR: {analysis['ocr_readiness_score']:.2f}")
        print(f"   Precisa de otimização: {analysis['needs_optimization']}")
        
        if analysis['optimization_suggestions']:
            print(f"   Sugestões de otimização:")
            for suggestion in analysis['optimization_suggestions']:
                print(f"     - {suggestion}")
        
    except Exception as e:
        print(f"❌ Erro na análise: {e}")
        return False
    
    return True

def test_image_optimization():
    """Testa a otimização de imagem para OCR"""
    
    print("\n🔧 TESTE DE OTIMIZAÇÃO DE IMAGEM PARA OCR")
    print("=" * 50)
    
    # Criar imagem de teste
    test_image_path = create_test_image()
    
    if not test_image_path:
        print("❌ Não foi possível criar imagem de teste")
        return False
    
    optimizer = ImageOCROptimizer()
    
    # Carregar imagem
    image = cv2.imread(test_image_path)
    
    if image is None:
        print("❌ Não foi possível carregar imagem de teste")
        return False
    
    print(f"📄 Otimizando imagem: {Path(test_image_path).name}")
    print("-" * 40)
    
    try:
        # Testar diferentes métodos de binarização
        methods = ['otsu', 'adaptive', 'local']
        
        for method in methods:
            print(f"\n🔄 Testando método: {method}")
            
            result = optimizer.optimize_for_ocr(image, target_dpi=300, binarization_method=method)
            
            if result["success"]:
                print(f"✅ Otimização bem-sucedida!")
                print(f"   Otimizações aplicadas: {', '.join(result['optimizations_applied'])}")
                print(f"   Score de melhoria: {result['improvement_score']:.2f}")
                print(f"   Score original: {result['original_analysis']['ocr_readiness_score']:.2f}")
                print(f"   Score final: {result['final_analysis']['ocr_readiness_score']:.2f}")
                
                # Salvar imagem otimizada
                output_path = f"test_output/test_image_optimized_{method}.png"
                cv2.imwrite(output_path, result['optimized_image'])
                print(f"   Imagem salva: {output_path}")
            else:
                print(f"❌ Falha na otimização: {result.get('error', 'Erro desconhecido')}")
        
    except Exception as e:
        print(f"❌ Erro na otimização: {e}")
        return False
    
    return True

def test_pdf_optimization():
    """Testa a otimização de PDF para OCR"""
    
    print("\n📄 TESTE DE OTIMIZAÇÃO DE PDF PARA OCR")
    print("=" * 45)
    
    # Verificar se existem arquivos de exemplo
    example_files = []
    
    examples_dir = Path("../../exemplos")
    if examples_dir.exists():
        pdf_files = list(examples_dir.glob("*.pdf"))
        if pdf_files:
            example_files.extend(pdf_files[:2])  # Pegar os primeiros 2 PDFs
    
    if not example_files:
        print("❌ Nenhum arquivo PDF encontrado para teste")
        return False
    
    print(f"📁 Encontrados {len(example_files)} PDFs para teste:")
    for file in example_files:
        print(f"   - {file.name}")
    
    print("\n📄 Iniciando testes de otimização...")
    
    # Criar diretório de saída
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)
    
    results = []
    
    for i, file_path in enumerate(example_files):
        print(f"\n📄 Teste {i+1}/{len(example_files)}: {file_path.name}")
        print("-" * 40)
        
        try:
            # Testar otimização
            start_time = datetime.now()
            
            # Gerar nome do arquivo de saída
            output_filename = f"{file_path.stem}_ocr_optimized{file_path.suffix}"
            output_path = output_dir / output_filename
            
            result = optimize_pdf_for_ocr(str(file_path), str(output_path))
            
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds()
            
            if result["success"]:
                print(f"✅ Sucesso!")
                print(f"   Páginas processadas: {result['optimization_results']['pages_processed']}")
                print(f"   Páginas otimizadas: {result['optimization_results']['pages_optimized']}")
                print(f"   Otimizações aplicadas: {', '.join(set(result['optimization_results']['optimizations_applied']))}")
                print(f"   Melhoria média: {result['average_improvement']:.2f}")
                print(f"   Arquivo original: {result['file_size_original']:,} bytes")
                print(f"   Arquivo otimizado: {result['file_size_optimized']:,} bytes")
                print(f"   Mudança no tamanho: {result['size_change_percentage']}%")
                
                # Mostrar configurações de otimização
                settings = result['optimization_settings']
                print(f"   Configurações:")
                print(f"     DPI alvo: {settings['target_dpi']}")
                print(f"     Método de binarização: {settings['binarization_method']}")
                
                print(f"   ⏱️  Tempo de processamento: {processing_time:.2f}s")
                
                # Salvar resultado
                clean_result = {
                    "file_name": file_path.name,
                    "processing_time": processing_time,
                    "success": result["success"],
                    "pages_processed": result["optimization_results"]["pages_processed"],
                    "pages_optimized": result["optimization_results"]["pages_optimized"],
                    "optimizations_applied": list(set(result["optimization_results"]["optimizations_applied"])),
                    "average_improvement": result["average_improvement"],
                    "file_size_original": result["file_size_original"],
                    "file_size_optimized": result["file_size_optimized"],
                    "size_change_percentage": result["size_change_percentage"],
                    "optimization_settings": result["optimization_settings"]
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
    results_file = output_dir / "image_ocr_optimization_results.json"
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
        
        # Contar otimizações aplicadas
        all_optimizations = []
        for r in results:
            if r.get("success", False):
                all_optimizations.extend(r.get("optimizations_applied", []))
        
        if all_optimizations:
            from collections import Counter
            optimizations_count = Counter(all_optimizations)
            print(f"🔧 Otimizações aplicadas:")
            for opt, count in optimizations_count.items():
                print(f"   {opt}: {count} vezes")
        
        # Estatísticas de melhoria
        improvements = [r.get("average_improvement", 0) for r in results if r.get("success", False)]
        if improvements:
            avg_improvement = sum(improvements) / len(improvements)
            print(f"📈 Melhoria média: {avg_improvement:.2f}")
    
    print(f"\n📁 Resultados salvos em: {results_file}")
    
    return successful_tests > 0

def test_batch_optimization():
    """Testa otimização em lote"""
    
    print("\n📁 TESTE DE OTIMIZAÇÃO EM LOTE")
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
    
    optimizer = ImageOCROptimizer()
    output_dir = Path("test_output/batch_ocr_optimization")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 Processando {len(example_files)} arquivos em lote...")
    
    try:
        start_time = datetime.now()
        
        result = optimizer.batch_optimize(
            [str(f) for f in example_files],
            str(output_dir),
            target_dpi=300,
            binarization_method='otsu'
        )
        
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        if result["success"]:
            print(f"✅ Otimização em lote concluída!")
            print(f"   Arquivos processados: {result['total_files']}")
            print(f"   Sucessos: {result['successful']}")
            print(f"   Falhas: {result['failed']}")
            print(f"   Tempo total: {processing_time:.2f}s")
            print(f"   Tempo médio por arquivo: {processing_time/result['total_files']:.2f}s")
            print(f"   Diretório de saída: {result['output_directory']}")
            
            # Mostrar resultados individuais
            for i, file_result in enumerate(result['results']):
                if file_result['success']:
                    print(f"   📄 {Path(example_files[i]).name}: ✅ Otimizado")
                else:
                    print(f"   📄 {Path(example_files[i]).name}: ❌ {file_result.get('error', 'Erro')}")
        else:
            print(f"❌ Falha na otimização em lote: {result.get('error', 'Erro desconhecido')}")
            
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")

if __name__ == "__main__":
    print("🚀 Iniciando testes do sistema de otimização de imagem para OCR...")
    
    # Criar diretório de saída
    os.makedirs("test_output", exist_ok=True)
    
    # Executar testes
    success1 = test_image_analysis()
    
    if success1:
        success2 = test_image_optimization()
        
        if success2:
            success3 = test_pdf_optimization()
            
            if success3:
                test_batch_optimization()
                print("\n✅ Todos os testes concluídos!")
            else:
                print("\n❌ Testes de otimização de PDF falharam. Verifique os logs acima.")
                sys.exit(1)
        else:
            print("\n❌ Testes de otimização de imagem falharam. Verifique os logs acima.")
            sys.exit(1)
    else:
        print("\n❌ Testes de análise falharam. Verifique os logs acima.")
        sys.exit(1)
