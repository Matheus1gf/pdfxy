#!/usr/bin/env python3
"""
Script de teste para o sistema de avaliação de qualidade de imagem
"""

import sys
import os
import logging
from pathlib import Path
import json
from datetime import datetime

# Adicionar o diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from image_quality_assessor import ImageQualityAssessor, assess_image_quality

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_image_quality_assessment():
    """Testa o sistema de avaliação de qualidade de imagem"""
    
    print("🧪 TESTE DO SISTEMA DE AVALIAÇÃO DE QUALIDADE DE IMAGEM")
    print("=" * 60)
    
    # Verificar se existem arquivos de exemplo
    example_files = []
    
    # Procurar por PDFs na pasta exemplos
    examples_dir = Path("../../exemplos")
    if examples_dir.exists():
        pdf_files = list(examples_dir.glob("*.pdf"))
        if pdf_files:
            example_files.extend(pdf_files[:3])  # Pegar os primeiros 3 PDFs
    
    # Procurar por imagens na pasta exemplos
    if examples_dir.exists():
        image_files = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            image_files.extend(list(examples_dir.glob(ext)))
        if image_files:
            example_files.extend(image_files[:2])  # Pegar as primeiras 2 imagens
    
    if not example_files:
        print("❌ Nenhum arquivo de exemplo encontrado na pasta exemplos/")
        print("   Crie alguns PDFs ou imagens para testar")
        return False
    
    print(f"📁 Encontrados {len(example_files)} arquivos para teste:")
    for file in example_files:
        print(f"   - {file.name}")
    
    print("\n📊 Iniciando testes de qualidade...")
    
    # Criar diretório de saída
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)
    
    results = []
    
    for i, file_path in enumerate(example_files):
        print(f"\n📄 Teste {i+1}/{len(example_files)}: {file_path.name}")
        print("-" * 40)
        
        try:
            # Testar avaliação de qualidade
            start_time = datetime.now()
            result = assess_image_quality(str(file_path))
            end_time = datetime.now()
            
            processing_time = (end_time - start_time).total_seconds()
            
            if result["success"]:
                if "single_image" in result:
                    # Imagem única
                    quality_data = result["quality_assessment"]
                    print(f"✅ Sucesso!")
                    print(f"   Score geral: {quality_data['overall_score']:.3f}")
                    print(f"   Nível de qualidade: {quality_data['quality_level']}")
                    print(f"   Qualidade adequada: {quality_data['is_good_quality']}")
                    print(f"   Problemas: {', '.join(quality_data.get('issues', []))}")
                    print(f"   Recomendações: {len(quality_data.get('recommendations', []))} sugestões")
                    
                    # Mostrar métricas detalhadas
                    metrics = quality_data.get("detailed_metrics", {})
                    if metrics:
                        print(f"   📐 Resolução: {metrics.get('resolution', {}).get('estimated_dpi', 0):.1f} DPI")
                        print(f"   🎨 Contraste: {metrics.get('contrast', {}).get('contrast_score', 0):.3f}")
                        print(f"   🔇 Ruído: {metrics.get('noise', {}).get('noise_score', 0):.3f}")
                        print(f"   🔍 Nitidez: {metrics.get('sharpness', {}).get('sharpness_score', 0):.3f}")
                        print(f"   💡 Brilho: {metrics.get('brightness', {}).get('brightness_score', 0):.3f}")
                    
                else:
                    # PDF com múltiplas páginas
                    print(f"✅ Sucesso!")
                    print(f"   Páginas analisadas: {result['total_pages']}")
                    print(f"   Score médio: {result['average_quality_score']:.3f}")
                    print(f"   Score mínimo: {result['min_quality_score']:.3f}")
                    print(f"   Score máximo: {result['max_quality_score']:.3f}")
                    print(f"   Distribuição: {result['quality_distribution']}")
                    
                    # Mostrar resumo por página
                    pages = result.get("pages", [])
                    if pages:
                        print(f"   📄 Resumo por página:")
                        for page in pages[:3]:  # Mostrar apenas as primeiras 3 páginas
                            page_num = page["page_number"]
                            page_quality = page["quality_assessment"]
                            print(f"     Página {page_num}: {page_quality['quality_level']} ({page_quality['overall_score']:.3f})")
                        if len(pages) > 3:
                            print(f"     ... e mais {len(pages) - 3} páginas")
                
                print(f"   ⏱️  Tempo de processamento: {processing_time:.2f}s")
                
                # Salvar resultado (remover arrays numpy para serialização JSON)
                clean_result = {
                    "file_name": file_path.name,
                    "processing_time": processing_time,
                    "success": result["success"]
                }
                
                if "single_image" in result:
                    clean_result["single_image"] = True
                    clean_result["quality_assessment"] = result["quality_assessment"]
                else:
                    clean_result["single_image"] = False
                    clean_result["total_pages"] = result["total_pages"]
                    clean_result["average_quality_score"] = result["average_quality_score"]
                    clean_result["quality_distribution"] = result["quality_distribution"]
                    # Resumo das páginas
                    clean_result["pages_summary"] = [
                        {
                            "page_number": page["page_number"],
                            "quality_level": page["quality_assessment"]["quality_level"],
                            "overall_score": page["quality_assessment"]["overall_score"],
                            "issues": page["quality_assessment"].get("issues", [])
                        }
                        for page in result["pages"]
                    ]
                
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
    results_file = output_dir / "image_quality_results.json"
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
        
        # Contar distribuição de qualidade
        quality_levels = {"excellent": 0, "good": 0, "fair": 0, "poor": 0}
        total_pages = 0
        
        for r in results:
            if r.get("success", False):
                if r.get("single_image", False):
                    quality_level = r["quality_assessment"]["quality_level"]
                    if quality_level in quality_levels:
                        quality_levels[quality_level] += 1
                    total_pages += 1
                else:
                    distribution = r.get("quality_distribution", {})
                    for level, count in distribution.items():
                        if level in quality_levels:
                            quality_levels[level] += count
                    total_pages += r.get("total_pages", 0)
        
        print(f"📄 Total de páginas/imagens analisadas: {total_pages}")
        print(f"📊 Distribuição de qualidade:")
        for level, count in quality_levels.items():
            if count > 0:
                percentage = (count / total_pages) * 100 if total_pages > 0 else 0
                print(f"   {level.capitalize()}: {count} ({percentage:.1f}%)")
    
    print(f"\n📁 Resultados salvos em: {results_file}")
    
    return successful_tests > 0

def test_individual_metrics():
    """Testa métricas individuais de qualidade"""
    
    print("\n🔬 TESTE DE MÉTRICAS INDIVIDUAIS")
    print("=" * 40)
    
    # Criar uma imagem de teste
    import cv2
    import numpy as np
    
    # Criar imagem com diferentes características
    img = np.ones((400, 600, 3), dtype=np.uint8) * 128  # Imagem cinza média
    
    # Adicionar texto
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, 'TESTE DE QUALIDADE', (50, 200), font, 1, (0, 0, 0), 2)
    cv2.putText(img, 'Esta imagem deve ser analisada', (50, 250), font, 0.7, (0, 0, 0), 2)
    
    # Adicionar algumas formas para testar detecção
    cv2.rectangle(img, (100, 300), (200, 350), (255, 255, 255), -1)
    cv2.circle(img, (400, 325), 25, (0, 0, 0), 2)
    
    # Salvar imagem de teste
    test_img_path = "test_output/test_quality_image.png"
    cv2.imwrite(test_img_path, img)
    
    print(f"📸 Imagem de teste criada: {test_img_path}")
    
    # Testar assessor
    assessor = ImageQualityAssessor()
    
    print("\n🔍 Testando métricas individuais:")
    
    # Testar cada métrica
    metrics = [
        ("Resolução", assessor.assess_resolution),
        ("Contraste", assessor.assess_contrast),
        ("Ruído", assessor.assess_noise),
        ("Nitidez", assessor.assess_sharpness),
        ("Brilho", assessor.assess_brightness),
        ("Balanço de Cores", assessor.assess_color_balance)
    ]
    
    for metric_name, metric_func in metrics:
        try:
            result = metric_func(img)
            print(f"   {metric_name}:")
            
            if metric_name == "Resolução":
                print(f"     Dimensões: {result.get('width', 0)}x{result.get('height', 0)}")
                print(f"     DPI estimado: {result.get('estimated_dpi', 0):.1f}")
                print(f"     Score: {result.get('resolution_score', 0):.3f}")
            
            elif metric_name == "Contraste":
                print(f"     Score RMS: {result.get('rms_contrast', 0):.3f}")
                print(f"     Score Michelson: {result.get('michelson_contrast', 0):.3f}")
                print(f"     Score geral: {result.get('contrast_score', 0):.3f}")
            
            elif metric_name == "Ruído":
                print(f"     Sigma estimado: {result.get('sigma_estimate', 0):.3f}")
                print(f"     Score de ruído: {result.get('noise_score', 0):.3f}")
                print(f"     Nível: {result.get('noise_level', 'unknown')}")
            
            elif metric_name == "Nitidez":
                print(f"     Variância Laplaciana: {result.get('laplacian_variance', 0):.2f}")
                print(f"     Score de nitidez: {result.get('sharpness_score', 0):.3f}")
                print(f"     Nível: {result.get('sharpness_level', 'unknown')}")
            
            elif metric_name == "Brilho":
                print(f"     Brilho médio: {result.get('mean_brightness', 0):.3f}")
                print(f"     Score de brilho: {result.get('brightness_score', 0):.3f}")
                print(f"     Nível: {result.get('brightness_level', 'unknown')}")
            
            elif metric_name == "Balanço de Cores":
                if result.get('is_color', False):
                    print(f"     Score de balanço: {result.get('balance_score', 0):.3f}")
                    print(f"     Canal dominante: {result.get('dominant_channel', 'unknown')}")
                else:
                    print(f"     Imagem em escala de cinza")
            
        except Exception as e:
            print(f"   {metric_name}: ❌ Erro - {e}")
    
    # Testar avaliação geral
    print("\n🔗 Testando avaliação geral:")
    try:
        overall_result = assessor.assess_overall_quality(img)
        print(f"   Score geral: {overall_result['overall_score']:.3f}")
        print(f"   Nível de qualidade: {overall_result['quality_level']}")
        print(f"   Qualidade adequada: {overall_result['is_good_quality']}")
        print(f"   Problemas: {', '.join(overall_result.get('issues', []))}")
        print(f"   Recomendações: {len(overall_result.get('recommendations', []))} sugestões")
    except Exception as e:
        print(f"   ❌ Erro na avaliação geral: {e}")

if __name__ == "__main__":
    print("🚀 Iniciando testes do sistema de avaliação de qualidade...")
    
    # Criar diretório de saída
    os.makedirs("test_output", exist_ok=True)
    
    # Executar testes
    success = test_image_quality_assessment()
    
    if success:
        test_individual_metrics()
        print("\n✅ Todos os testes concluídos!")
    else:
        print("\n❌ Testes falharam. Verifique os logs acima.")
        sys.exit(1)
