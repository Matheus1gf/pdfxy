#!/usr/bin/env python3
"""
Script de teste para o sistema de otimização de imagens para OCR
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

from image_optimizer import ImageOptimizer, optimize_image_for_ocr, optimize_pdf_for_ocr

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_test_image():
    """Cria uma imagem de teste com texto"""
    try:
        # Criar imagem de teste
        img = np.ones((400, 600, 3), dtype=np.uint8) * 255  # Fundo branco
        
        # Adicionar texto simulado
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Texto principal
        cv2.putText(img, 'TESTE DE OCR', (50, 100), font, 2, (0, 0, 0), 3)
        cv2.putText(img, 'Este e um documento de teste', (50, 150), font, 1, (0, 0, 0), 2)
        cv2.putText(img, 'para validar a otimizacao', (50, 180), font, 1, (0, 0, 0), 2)
        cv2.putText(img, 'de imagens para OCR.', (50, 210), font, 1, (0, 0, 0), 2)
        
        # Adicionar algumas linhas
        cv2.line(img, (50, 250), (550, 250), (0, 0, 0), 2)
        cv2.putText(img, 'Linha 1: Conteudo importante', (50, 280), font, 0.8, (0, 0, 0), 1)
        cv2.putText(img, 'Linha 2: Mais informacoes', (50, 310), font, 0.8, (0, 0, 0), 1)
        cv2.putText(img, 'Linha 3: Dados finais', (50, 340), font, 0.8, (0, 0, 0), 1)
        
        # Salvar imagem de teste
        test_path = "test_output/test_image.png"
        cv2.imwrite(test_path, img)
        
        print(f"✅ Imagem de teste criada: {test_path}")
        return test_path
        
    except Exception as e:
        print(f"❌ Erro ao criar imagem de teste: {e}")
        return None

def test_image_analysis():
    """Testa a análise de imagens para OCR"""
    
    print("\n🔍 TESTE DE ANÁLISE DE IMAGENS PARA OCR")
    print("=" * 45)
    
    # Criar imagem de teste
    test_image_path = create_test_image()
    
    if not test_image_path:
        print("❌ Não foi possível criar imagem de teste")
        return False
    
    optimizer = ImageOptimizer()
    
    # Carregar imagem
    image = cv2.imread(test_image_path)
    
    print(f"\n📄 Analisando imagem: {Path(test_image_path).name}")
    print("-" * 35)
    
    try:
        analysis = optimizer.analyze_image_for_ocr(image)
        
        print(f"✅ Análise concluída!")
        print(f"   Formato: {analysis['image_shape']}")
        print(f"   Tipo: {analysis['image_type']}")
        
        # Mostrar análise de resolução
        if "resolution_analysis" in analysis:
            res = analysis["resolution_analysis"]
            print(f"   Resolução: {res['width']}x{res['height']}")
            print(f"   DPI estimado: {res['estimated_dpi']:.1f}")
            print(f"   Proporção: {res['aspect_ratio']:.2f}")
        
        # Mostrar análise de contraste
        if "contrast_analysis" in analysis:
            contrast = analysis["contrast_analysis"]
            print(f"   Contraste: {contrast['contrast_level']}")
            print(f"   Contraste Michelson: {contrast['michelson_contrast']:.3f}")
            print(f"   Entropia: {contrast['entropy']:.3f}")
        
        # Mostrar análise de ruído
        if "noise_analysis" in analysis:
            noise = analysis["noise_analysis"]
            print(f"   Ruído: {noise['noise_category']}")
            print(f"   Nível de ruído: {noise['noise_level']:.2f}")
        
        # Mostrar análise de densidade de texto
        if "text_density" in analysis:
            text = analysis["text_density"]
            print(f"   Densidade de texto: {text['text_density']}")
            print(f"   Densidade de bordas: {text['edge_density']:.3f}")
            print(f"   Componentes de texto: {text['num_text_components']}")
        
        # Mostrar recomendações
        if "optimization_recommendations" in analysis:
            recommendations = analysis["optimization_recommendations"]
            print(f"   Recomendações ({len(recommendations)}):")
            for rec in recommendations:
                print(f"     - {rec}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro na análise: {e}")
        return False

def test_image_optimization():
    """Testa a otimização de imagens"""
    
    print("\n🔧 TESTE DE OTIMIZAÇÃO DE IMAGENS")
    print("=" * 35)
    
    # Criar imagem de teste
    test_image_path = create_test_image()
    
    if not test_image_path:
        print("❌ Não foi possível criar imagem de teste")
        return False
    
    optimizer = ImageOptimizer()
    
    # Carregar imagem
    image = cv2.imread(test_image_path)
    
    print(f"\n📄 Otimizando imagem: {Path(test_image_path).name}")
    print("-" * 40)
    
    try:
        # Analisar imagem primeiro
        analysis = optimizer.analyze_image_for_ocr(image)
        recommendations = analysis.get("optimization_recommendations", ["basic_optimization"])
        
        print(f"🔄 Aplicando {len(recommendations)} otimizações...")
        
        # Otimizar imagem
        result = optimizer.optimize_for_ocr(image, recommendations)
        
        if result["success"]:
            print(f"✅ Otimização concluída!")
            print(f"   Otimizações aplicadas: {len(result['applied_optimizations'])}")
            for opt in result["applied_optimizations"]:
                print(f"     - {opt}")
            
            print(f"   Formato original: {result['original_shape']}")
            print(f"   Formato otimizado: {result['optimized_shape']}")
            
            # Salvar imagem otimizada
            optimized_path = "test_output/test_image_optimized.png"
            cv2.imwrite(optimized_path, result["optimized_image"])
            print(f"   Imagem otimizada salva: {optimized_path}")
            
            return True
        else:
            print(f"❌ Falha na otimização: {result.get('error', 'Erro desconhecido')}")
            return False
        
    except Exception as e:
        print(f"❌ Erro na otimização: {e}")
        return False

def test_pdf_optimization():
    """Testa a otimização de PDFs"""
    
    print("\n📄 TESTE DE OTIMIZAÇÃO DE PDFs PARA OCR")
    print("=" * 40)
    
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
        print("-" * 45)
        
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
                print(f"   Otimizações aplicadas: {len(result['optimization_results']['optimizations_applied'])}")
                print(f"   Score médio OCR: {result['average_ocr_readiness_score']:.3f}")
                print(f"   Arquivo original: {result['file_size_original']:,} bytes")
                print(f"   Arquivo otimizado: {result['file_size_optimized']:,} bytes")
                print(f"   Mudança no tamanho: {result['size_change_percentage']:.1f}%")
                
                # Mostrar otimizações aplicadas
                optimizations = result['optimization_results']['optimizations_applied']
                if optimizations:
                    print(f"   Otimizações:")
                    from collections import Counter
                    opt_count = Counter(optimizations)
                    for opt, count in opt_count.items():
                        print(f"     {opt}: {count} vezes")
                
                # Mostrar scores OCR por página
                scores = result['optimization_results']['ocr_readiness_scores']
                if scores:
                    print(f"   Scores OCR por página:")
                    for score_info in scores[:5]:  # Mostrar apenas as primeiras 5 páginas
                        print(f"     Página {score_info['page']}: {score_info['score']:.3f}")
                    if len(scores) > 5:
                        print(f"     ... e mais {len(scores) - 5} páginas")
                
                print(f"   ⏱️  Tempo de processamento: {processing_time:.2f}s")
                
                # Salvar resultado
                clean_result = {
                    "file_name": file_path.name,
                    "processing_time": processing_time,
                    "success": result["success"],
                    "pages_processed": result["optimization_results"]["pages_processed"],
                    "pages_optimized": result["optimization_results"]["pages_optimized"],
                    "optimizations_applied": result["optimization_results"]["optimizations_applied"],
                    "average_ocr_score": result["average_ocr_readiness_score"],
                    "file_size_original": result["file_size_original"],
                    "file_size_optimized": result["file_size_optimized"],
                    "size_change_percentage": result["size_change_percentage"]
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
    results_file = output_dir / "image_optimization_results.json"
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
            opt_count = Counter(all_optimizations)
            print(f"🔧 Otimizações mais aplicadas:")
            for opt, count in opt_count.most_common(5):
                print(f"   {opt}: {count} vezes")
        
        # Estatísticas de score OCR
        ocr_scores = [r.get("average_ocr_score", 0) for r in results if r.get("success", False)]
        if ocr_scores:
            avg_ocr_score = sum(ocr_scores) / len(ocr_scores)
            print(f"📊 Score médio OCR: {avg_ocr_score:.3f}")
            print(f"📊 Score OCR range: {min(ocr_scores):.3f} - {max(ocr_scores):.3f}")
    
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
    
    optimizer = ImageOptimizer()
    output_dir = Path("test_output/batch_optimization")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 Processando {len(example_files)} arquivos em lote...")
    
    try:
        start_time = datetime.now()
        
        result = optimizer.batch_optimize(
            [str(f) for f in example_files],
            str(output_dir)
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
    print("🚀 Iniciando testes do sistema de otimização de imagens para OCR...")
    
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
