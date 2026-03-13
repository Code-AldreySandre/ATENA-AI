import pytest
from langchain_core.messages import SystemMessage, HumanMessage
from src.prompts.prompt_builder_target import build_target_message, get_contexto_taxonomia

#  MOCKS 
@pytest.fixture
def mock_encode_image(monkeypatch):
    """Simula a função de encode_image para retornar uma string base64 fake."""
    def mock_return(path):
        if path == "valid_image.png":
            return "BASE64_FAKE_STRING"
        return ""
    
    # Substitui a função real pela fake dentro do módulo testado
    monkeypatch.setattr("src.utils.prompt_builder_target.encode_image", mock_return)

def test_logica_de_blocos_taxonomia():
    """Verifica se o ID da questão direciona para o Bloco correto."""
    # Teste Limite Inferior Matemática
    bloco, _ = get_contexto_taxonomia(1)
    assert bloco == "I. MATEMÁTICA"
    
    # Teste Limite Superior Matemática
    bloco, _ = get_contexto_taxonomia(20)
    assert bloco == "I. MATEMÁTICA"
    
    # Teste Fundamentos
    bloco, _ = get_contexto_taxonomia(35)
    assert bloco == "II. FUNDAMENTOS DA COMPUTAÇÃO"
    
    # Teste Tecnologia
    bloco, _ = get_contexto_taxonomia(60)
    assert bloco == "III. TECNOLOGIA DA COMPUTAÇÃO"

def test_build_target_message_sem_imagem():
    """Verifica a estrutura do prompt apenas com texto."""
    q_id = 10
    texto = "Qual a integral de x^2?"
    gabarito = "B"
    
    messages = build_target_message(q_id, texto, gabarito)
    
    #  Verifica se retornou uma lista com 2 mensagens
    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    
    # Verifica se o System Prompt contém as instruções chave
    sys_content = messages[0].content
    assert "I. MATEMÁTICA" in sys_content  # O contexto do bloco
    assert "Gabarito Oficial: B" in sys_content # A dica do gabarito
    
    # Verifica o Payload do Usuário 
    user_content = messages[1].content
    assert isinstance(user_content, list)
    assert len(user_content) == 1
    assert user_content[0]["type"] == "text"
    assert texto in user_content[0]["text"]

def test_build_target_message_com_imagem(mock_encode_image):
    """Verifica a estrutura do prompt multimodal (Texto + Imagem)."""
    q_id = 55
    texto = "Analise o diagrama abaixo."
    gabarito = "A"
    imagens = ["valid_image.png"] # O mock vai aceitar esse nome
    
    messages = build_target_message(q_id, texto, gabarito, images_paths=imagens)
    
    user_content = messages[1].content
    
    # Agora deve ter 2 itens: Texto e Imagem
    assert len(user_content) == 2
    
    # Verifica item 1 (Texto)
    assert user_content[0]["type"] == "text"
    
    # Verifica item 2 (Imagem)
    img_payload = user_content[1]
    assert img_payload["type"] == "image_url"
    assert img_payload["image_url"]["url"] == "data:image/jpeg;base64,BASE64_FAKE_STRING"

def test_build_target_message_imagem_invalida(mock_encode_image):
    """Se a imagem falhar ao carregar, o prompt deve seguir só com texto."""
    messages = build_target_message(1, "Texto", "A", images_paths=["arquivo_inexistente.png"])
    
    user_content = messages[1].content
    # Deve ter apenas o txto
    assert len(user_content) == 1
    assert user_content[0]["type"] == "text"