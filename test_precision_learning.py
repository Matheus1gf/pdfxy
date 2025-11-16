#!/usr/bin/env python3
"""
Teste de Precisão - Sistema de Aprendizado de Precisão
"""

import sys
import os
sys.path.append('/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/microservices/ai-service')

from precision_learning_detector import PrecisionLearningDetector
import json

def test_precision_learning():
    print("🎯 Testando sistema de aprendizado de precisão...")
    
    try:
        # Inicializar detector
        detector = PrecisionLearningDetector()
        print("✅ Detector de precisão inicializado com sucesso")
        
        # Testar com PDF de exemplo
        pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
        
        if os.path.exists(pdf_path):
            print(f"📄 Processando: {pdf_path}")
            result = detector.process_pdf(pdf_path)
            
            print(f"📊 Resultado:")
            print(f"   - Páginas: {result['numpages']}")
            
            total_fields = 0
            for page in result['pages']:
                fields_count = len(page['elements'])
                total_fields += fields_count
                print(f"   - Página {page['page']}: {fields_count} campos")
            
            print(f"   - Total de campos detectados: {total_fields}")
            
            # Mostrar alguns campos como exemplo
            if result['pages'] and result['pages'][0]['elements']:
                print("\n🎯 Primeiros campos detectados:")
                for i, field in enumerate(result['pages'][0]['elements'][:10]):
                    print(f"   {i+1}. {field['key']} - ({field['point']['X']}, {field['point']['Y']})")
            
            return result
            
        else:
            print(f"❌ Arquivo não encontrado: {pdf_path}")
            return None
            
    except Exception as e:
        print(f"❌ Erro no teste: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    result = test_precision_learning()
    if result:
        print("\n🎉 Teste de precisão concluído com sucesso!")
    else:
        print("\n💥 Teste de precisão falhou!")
