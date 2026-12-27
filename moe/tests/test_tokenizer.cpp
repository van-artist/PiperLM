#include <iostream>
#include <vector>
#include <string>

#include <tokenizer/Tokenizer.hpp>

int main(int argc, char **argv)
{
    if (argc < 2 || !*argv[1]) {
        std::cerr << "Usage: " << argv[0] << " MODEL_DIR [options]\n";
        return 2;
    }
    const char *model_path = argv[1];
    std::string tok_path = std::string(model_path) + "/tokenizer.json";

    Tokenizer tokenizer(tok_path);

    std::string text;
    std::cout << "请输入要测试的文本: ";
    std::getline(std::cin, text);
    if (text.empty())
        text = "Hello World";

    std::cout << "[TEST] Input text: " << text << std::endl;

    // encode
    std::vector<int> ids = tokenizer.encode(text);
    std::cout << "[TEST] Encoded IDs: ";
    for (int id : ids)
        std::cout << id << " ";
    std::cout << std::endl;

    // decode 全部
    std::string decoded = tokenizer.decode(ids);
    std::cout << "[TEST] Decoded (all): " << decoded << std::endl;

    // decode 每个 token，方便对齐
    std::cout << "[TEST] Stepwise decode:" << std::endl;
    for (size_t i = 0; i < ids.size(); ++i)
    {
        std::string tok_str = tokenizer.decode({ids[i]});
        std::cout << "  id=" << ids[i] << " -> \"" << tok_str << "\"" << std::endl;
    }

    return 0;
}