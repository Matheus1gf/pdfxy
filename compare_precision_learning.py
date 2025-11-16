#!/usr/bin/env python3
"""
Comparador de Precisão - Sistema de Aprendizado de Precisão
Compara o mapeamento gerado com o JSON de referência
"""

import json
import sys
import os
sys.path.append('/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/microservices/ai-service')

from precision_learning_detector import PrecisionLearningDetector

def load_reference_json(json_path):
    """Carrega JSON de referência"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def compare_precision_mappings(reference_data, generated_data):
    """Compara mapeamentos de precisão"""
    print("🎯 Comparando mapeamentos de precisão...")
    
    # Estatísticas gerais
    ref_pages = len(reference_data['pages'])
    gen_pages = len(generated_data['pages'])
    
    print(f"📊 Estatísticas Gerais:")
    print(f"   - Páginas de referência: {ref_pages}")
    print(f"   - Páginas geradas: {gen_pages}")
    
    total_ref_fields = 0
    total_gen_fields = 0
    exact_matches = 0
    close_matches = 0
    partial_matches = 0
    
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
        page_exact_matches = 0
        page_close_matches = 0
        page_partial_matches = 0
        
        for ref_field in ref_fields:
            ref_key = ref_field['key']
            ref_x = ref_field['point']['X']
            ref_y = ref_field['point']['Y']
            
            # Buscar correspondência
            exact_match = False
            close_match = False
            partial_match = False
            
            for gen_field in gen_fields:
                gen_key = gen_field['key']
                gen_x = gen_field['point']['X']
                gen_y = gen_field['point']['Y']
                
                # Correspondência exata de chave
                if ref_key == gen_key:
                    exact_match = True
                    break
                
                # Correspondência próxima (mesmo tipo de campo e posição próxima)
                if (ref_key.split('.')[0] == gen_key.split('.')[0] and 
                    abs(ref_x - gen_x) < 30 and abs(ref_y - gen_y) < 30):
                    close_match = True
                
                # Correspondência parcial (mesmo tipo de campo)
                elif ref_key.split('.')[0] == gen_key.split('.')[0]:
                    partial_match = True
            
            if exact_match:
                page_exact_matches += 1
                exact_matches += 1
            elif close_match:
                page_close_matches += 1
                close_matches += 1
            elif partial_match:
                page_partial_matches += 1
                partial_matches += 1
        
        print(f"   - Correspondências exatas: {page_exact_matches}")
        print(f"   - Correspondências próximas: {page_close_matches}")
        print(f"   - Correspondências parciais: {page_partial_matches}")
    
    # Calcular precisão
    precision_exact = (exact_matches / total_ref_fields * 100) if total_ref_fields > 0 else 0
    precision_close = ((exact_matches + close_matches) / total_ref_fields * 100) if total_ref_fields > 0 else 0
    precision_partial = ((exact_matches + close_matches + partial_matches) / total_ref_fields * 100) if total_ref_fields > 0 else 0
    recall = (exact_matches / total_gen_fields * 100) if total_gen_fields > 0 else 0
    
    print(f"\n🎯 Resultados da Comparação de Precisão:")
    print(f"   - Total de campos de referência: {total_ref_fields}")
    print(f"   - Total de campos gerados: {total_gen_fields}")
    print(f"   - Correspondências exatas: {exact_matches}")
    print(f"   - Correspondências próximas: {close_matches}")
    print(f"   - Correspondências parciais: {partial_matches}")
    print(f"   - Precisão exata: {precision_exact:.1f}%")
    print(f"   - Precisão com correspondências próximas: {precision_close:.1f}%")
    print(f"   - Precisão com correspondências parciais: {precision_partial:.1f}%")
    print(f"   - Recall: {recall:.1f}%")
    
    return {
        'total_ref_fields': total_ref_fields,
        'total_gen_fields': total_gen_fields,
        'exact_matches': exact_matches,
        'close_matches': close_matches,
        'partial_matches': partial_matches,
        'precision_exact': precision_exact,
        'precision_close': precision_close,
        'precision_partial': precision_partial,
        'recall': recall
    }

def analyze_field_types_precision(reference_data, generated_data):
    """Analisa tipos de campos detectados com precisão"""
    print("\n🔬 Análise de Tipos de Campos (Precisão):")
    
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
    
    # Análise de campos específicos importantes
    important_fields = ['tit', 'empresa', 'dep', 'proposta']
    print(f"\n🎯 Análise de Campos Importantes:")
    
    for field_type in important_fields:
        ref_count = sum(1 for page in reference_data['pages'] 
                       for field in page['elements'] 
                       if field['key'].startswith(field_type))
        gen_count = sum(1 for page in generated_data['pages'] 
                       for field in page['elements'] 
                       if field['key'].startswith(field_type))
        
        print(f"   - {field_type}: {gen_count}/{ref_count} campos detectados")

def main():
    print("🎯 Teste de Precisão - Sistema de Aprendizado de Precisão")
    print("=" * 70)
    
    try:
        # Carregar JSON de referência
        ref_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.json"
        reference_data = load_reference_json(ref_path)
        print(f"✅ JSON de referência carregado: {ref_path}")
        
        # Gerar mapeamento com sistema de precisão
        detector = PrecisionLearningDetector()
        pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
        generated_data = detector.process_pdf(pdf_path)
        print(f"✅ Mapeamento gerado com sistema de precisão")
        
        # Comparar mapeamentos
        results = compare_precision_mappings(reference_data, generated_data)
        
        # Analisar tipos de campos
        analyze_field_types_precision(reference_data, generated_data)
        
        # Conclusão
        print(f"\n🎉 Conclusão:")
        if results['precision_exact'] > 30:
            print(f"   ✅ EXCELENTE! Precisão exata: {results['precision_exact']:.1f}%")
        elif results['precision_close'] > 50:
            print(f"   ✅ MUITO BOM! Precisão com correspondências próximas: {results['precision_close']:.1f}%")
        elif results['precision_partial'] > 70:
            print(f"   ✅ BOM! Precisão com correspondências parciais: {results['precision_partial']:.1f}%")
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
        print(f"   - Precisão parcial: {results['precision_partial']:.1f}%")
        print(f"   - Recall: {results['recall']:.1f}%")
