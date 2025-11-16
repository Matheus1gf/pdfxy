#!/usr/bin/env python3
"""
Comparador de Precisão - Sistema de Aprendizado Inteligente
Compara o mapeamento gerado com o JSON de referência
"""

import json
import sys
import os
sys.path.append('/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/microservices/ai-service')

from smart_learning_detector import SmartLearningDetector

def load_reference_json(json_path):
    """Carrega JSON de referência"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def compare_mappings(reference_data, generated_data):
    """Compara mapeamentos"""
    print("🔍 Comparando mapeamentos...")
    
    # Estatísticas gerais
    ref_pages = len(reference_data['pages'])
    gen_pages = len(generated_data['pages'])
    
    print(f"📊 Estatísticas Gerais:")
    print(f"   - Páginas de referência: {ref_pages}")
    print(f"   - Páginas geradas: {gen_pages}")
    
    total_ref_fields = 0
    total_gen_fields = 0
    matches = 0
    close_matches = 0
    
    # Comparar por página
    for page_num in range(min(ref_pages, gen_pages)):
        ref_page = reference_data['pages'][page_num]
        gen_page = generated_data['pages'][page_num]
        
        ref_fields = ref_page['elements']
        gen_fields = gen_page['elements']
        
        total_ref_fields += len(ref_fields)
        total_gen_fields += len(gen_fields)
        
        print(f"\n📄 Página {page_num + 1}:")
        print(f"   - Campos de referência: {len(ref_fields)}")
        print(f"   - Campos gerados: {len(gen_fields)}")
        
        # Comparar campos
        page_matches = 0
        page_close_matches = 0
        
        for ref_field in ref_fields:
            ref_key = ref_field['key']
            ref_x = ref_field['point']['X']
            ref_y = ref_field['point']['Y']
            
            # Buscar correspondência exata
            exact_match = False
            close_match = False
            
            for gen_field in gen_fields:
                gen_key = gen_field['key']
                gen_x = gen_field['point']['X']
                gen_y = gen_field['point']['Y']
                
                # Correspondência exata de chave
                if ref_key == gen_key:
                    exact_match = True
                    break
                
                # Correspondência próxima (mesmo tipo de campo)
                if (ref_key.split('.')[0] == gen_key.split('.')[0] and 
                    abs(ref_x - gen_x) < 50 and abs(ref_y - gen_y) < 50):
                    close_match = True
            
            if exact_match:
                page_matches += 1
                matches += 1
            elif close_match:
                page_close_matches += 1
                close_matches += 1
        
        print(f"   - Correspondências exatas: {page_matches}")
        print(f"   - Correspondências próximas: {page_close_matches}")
    
    # Calcular precisão
    precision_exact = (matches / total_ref_fields * 100) if total_ref_fields > 0 else 0
    precision_close = ((matches + close_matches) / total_ref_fields * 100) if total_ref_fields > 0 else 0
    recall = (matches / total_gen_fields * 100) if total_gen_fields > 0 else 0
    
    print(f"\n🎯 Resultados da Comparação:")
    print(f"   - Total de campos de referência: {total_ref_fields}")
    print(f"   - Total de campos gerados: {total_gen_fields}")
    print(f"   - Correspondências exatas: {matches}")
    print(f"   - Correspondências próximas: {close_matches}")
    print(f"   - Precisão exata: {precision_exact:.1f}%")
    print(f"   - Precisão com correspondências próximas: {precision_close:.1f}%")
    print(f"   - Recall: {recall:.1f}%")
    
    return {
        'total_ref_fields': total_ref_fields,
        'total_gen_fields': total_gen_fields,
        'exact_matches': matches,
        'close_matches': close_matches,
        'precision_exact': precision_exact,
        'precision_close': precision_close,
        'recall': recall
    }

def analyze_field_types(reference_data, generated_data):
    """Analisa tipos de campos detectados"""
    print("\n🔬 Análise de Tipos de Campos:")
    
    ref_field_types = set()
    gen_field_types = set()
    
    for page in reference_data['pages']:
        for field in page['elements']:
            field_type = field['key'].split('.')[0]
            ref_field_types.add(field_type)
    
    for page in generated_data['pages']:
        for field in page['elements']:
            field_type = field['key'].split('.')[0]
            gen_field_types.add(field_type)
    
    print(f"   - Tipos de campos de referência: {len(ref_field_types)}")
    print(f"   - Tipos de campos gerados: {len(gen_field_types)}")
    
    common_types = ref_field_types.intersection(gen_field_types)
    print(f"   - Tipos comuns: {len(common_types)}")
    
    print(f"\n📋 Tipos de referência: {sorted(ref_field_types)}")
    print(f"📋 Tipos gerados: {sorted(gen_field_types)}")
    print(f"📋 Tipos comuns: {sorted(common_types)}")

def main():
    print("🧪 Teste de Precisão - Sistema de Aprendizado Inteligente")
    print("=" * 60)
    
    try:
        # Carregar JSON de referência
        ref_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.json"
        reference_data = load_reference_json(ref_path)
        print(f"✅ JSON de referência carregado: {ref_path}")
        
        # Gerar mapeamento com sistema inteligente
        detector = SmartLearningDetector()
        pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
        generated_data = detector.process_pdf(pdf_path)
        print(f"✅ Mapeamento gerado com sistema inteligente")
        
        # Comparar mapeamentos
        results = compare_mappings(reference_data, generated_data)
        
        # Analisar tipos de campos
        analyze_field_types(reference_data, generated_data)
        
        # Conclusão
        print(f"\n🎉 Conclusão:")
        if results['precision_exact'] > 50:
            print(f"   ✅ EXCELENTE! Precisão exata: {results['precision_exact']:.1f}%")
        elif results['precision_close'] > 70:
            print(f"   ✅ BOM! Precisão com correspondências próximas: {results['precision_close']:.1f}%")
        else:
            print(f"   ⚠️ PRECISA MELHORAR! Precisão: {results['precision_exact']:.1f}%")
        
        return results
        
    except Exception as e:
        print(f"❌ Erro no teste de precisão: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = main()
    if results:
        print(f"\n📊 Resumo Final:")
        print(f"   - Precisão exata: {results['precision_exact']:.1f}%")
        print(f"   - Precisão próxima: {results['precision_close']:.1f}%")
        print(f"   - Recall: {results['recall']:.1f}%")
