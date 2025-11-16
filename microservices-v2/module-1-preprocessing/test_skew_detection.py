#!/usr/bin/env python3
"""
Script de teste para o sistema de detecção e correção de skew
"""

import sys
import os
import logging
from pathlib import Path
import json
from datetime import datetime

# Adicionar o diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from skew_detector import SkewDetector, detect_and_correct_skew

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_skew_detection():
    """Testa o sistema de detecção de skew"""
    
    print("🧪 TESTE DO SISTEMA DE DETECÇÃO DE SKEW")
    print("=" * 50)
    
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
    
    print("\n🔍 Iniciando testes...")
    
    # Criar diretório de saída
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)
    
    results = []
    
    for i, file_path in enumerate(example_files):
        print(f"\n📄 Teste {i+1}/{len(example_files)}: {file_path.name}")
        print("-" * 30)
        
        try:
            # Testar detecção de skew
            start_time = datetime.now()
            result = detect_and_correct_skew(str(file_path))
            end_time = datetime.now()
            
            processing_time = (end_time - start_time).total_seconds()
            
            if result["success"]:
                if "single_image" in result:
                    # Imagem única
                    skew_data = result["skew_detection"]
                    print(f"✅ Sucesso!")
                    print(f"   Ângulo detectado: {skew_data['final_angle']:.2f}°")
                    print(f"   Confiança: {skew_data['final_confidence']:.3f}")
                    print(f"   Precisa correção: {skew_data['needs_correction']}")
                    print(f"   Métodos usados: {', '.join(skew_data['methods'].keys())}")
                    
                    if skew_data["needs_correction"]:
                        print(f"   🔄 Correção aplicada!")
                    
                else:
                    # PDF com múltiplas páginas
                    print(f"✅ Sucesso!")
                    print(f"   Páginas analisadas: {result['total_pages']}")
                    print(f"   Páginas corrigidas: {result['pages_needing_correction']}")
                    print(f"   Ângulo médio: {result['average_angle']:.2f}°")
                    print(f"   Confiança média: {result['average_confidence']:.3f}")
                    
                    if result['pages_needing_correction'] > 0:
                        print(f"   🔄 {result['pages_needing_correction']} páginas corrigidas!")
                
                print(f"   ⏱️  Tempo de processamento: {processing_time:.2f}s")
                
                # Salvar resultado (remover arrays numpy para serialização JSON)
                clean_result = {
                    "file_name": file_path.name,
                    "processing_time": processing_time,
                    "success": result["success"]
                }
                
                if "single_image" in result:
                    clean_result["single_image"] = True
                    clean_result["skew_detection"] = result["skew_detection"]
                else:
                    clean_result["single_image"] = False
                    clean_result["total_pages"] = result["total_pages"]
                    clean_result["pages_needing_correction"] = result["pages_needing_correction"]
                    clean_result["average_angle"] = result["average_angle"]
                    clean_result["average_confidence"] = result["average_confidence"]
                    # Remover detalhes das páginas que contêm arrays numpy
                    clean_result["pages_summary"] = [
                        {
                            "page_number": page["page_number"],
                            "corrected": page["corrected"],
                            "skew_angle": page["skew_detection"]["final_angle"],
                            "confidence": page["skew_detection"]["final_confidence"]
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
    results_file = output_dir / "skew_detection_results.json"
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
        
        # Contar correções aplicadas
        corrections_applied = 0
        for r in results:
            if r.get("success", False):
                if r.get("single_image", False):
                    if r.get("skew_detection", {}).get("needs_correction", False):
                        corrections_applied += 1
                else:
                    if r.get("pages_needing_correction", 0) > 0:
                        corrections_applied += 1
        
        print(f"🔄 Correções aplicadas: {corrections_applied}/{successful_tests}")
    
    print(f"\n📁 Resultados salvos em: {results_file}")
    
    return successful_tests > 0

def test_individual_methods():
    """Testa métodos individuais de detecção"""
    
    print("\n🔬 TESTE DE MÉTODOS INDIVIDUAIS")
    print("=" * 40)
    
    # Criar uma imagem de teste simples
    import cv2
    import numpy as np
    
    # Criar imagem com texto rotacionado
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # Adicionar texto
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, 'TESTE DE SKEW DETECTION', (50, 200), font, 1, (0, 0, 0), 2)
    cv2.putText(img, 'Este texto deve ser detectado', (50, 250), font, 0.7, (0, 0, 0), 2)
    
    # Salvar imagem de teste
    test_img_path = "test_output/test_image.png"
    cv2.imwrite(test_img_path, img)
    
    print(f"📸 Imagem de teste criada: {test_img_path}")
    
    # Testar detector
    detector = SkewDetector()
    
    # Pré-processar imagem
    processed = detector.preprocess_image(img)
    
    # Testar cada método
    methods = [
        ("Hough Lines", detector.detect_skew_hough_lines),
        ("Projection Profile", detector.detect_skew_projection_profile),
        ("Contours", detector.detect_skew_contours)
    ]
    
    print("\n🔍 Testando métodos individuais:")
    
    for method_name, method_func in methods:
        try:
            angle, confidence = method_func(processed)
            print(f"   {method_name}:")
            print(f"     Ângulo: {angle:.2f}°")
            print(f"     Confiança: {confidence:.3f}")
        except Exception as e:
            print(f"   {method_name}: ❌ Erro - {e}")
    
    # Testar método combinado
    print("\n🔗 Testando método combinado:")
    try:
        combined_result = detector.detect_skew_combined(img)
        print(f"   Ângulo final: {combined_result['final_angle']:.2f}°")
        print(f"   Confiança final: {combined_result['final_confidence']:.3f}")
        print(f"   Precisa correção: {combined_result['needs_correction']}")
    except Exception as e:
        print(f"   ❌ Erro no método combinado: {e}")

if __name__ == "__main__":
    print("🚀 Iniciando testes do sistema de detecção de skew...")
    
    # Criar diretório de saída
    os.makedirs("test_output", exist_ok=True)
    
    # Executar testes
    success = test_skew_detection()
    
    if success:
        test_individual_methods()
        print("\n✅ Todos os testes concluídos!")
    else:
        print("\n❌ Testes falharam. Verifique os logs acima.")
        sys.exit(1)
