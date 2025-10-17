#ifndef INC_HOTFISH_SHADERS_HPP
#define INC_HOTFISH_SHADERS_HPP

#include <unordered_map>
#include <map>
#include <memory>
#include <vector>
#include <stack>
#include <string>
#include <string_view>
#include <typeindex>

namespace hotfish {

class Shader;

namespace shader {

struct Float;
struct Vec2;
struct Vec3;
struct Vec4;

namespace ast {

template <typename TResult = void>
class Visitor;

class AbstractExpression {
protected:
    AbstractExpression() {}
public:
    virtual ~AbstractExpression() {}
    template <typename TResult>
    TResult accept(Visitor<TResult>& visitor) { 
        return visitor.dispatch(typeid(*this), this);
    }
};

template <typename TResult>
class Visitor {
    std::unordered_map<std::type_index, TResult (*)(AbstractExpression*)> delegates;
    TResult (*baseCase)(AbstractExpression*) = {};
public:
    Visitor() {}

    TResult dispatch(std::type_index tid, AbstractExpression* expr) {
        auto it = delegates.find(tid);
        if (it == delegates.end())
            if (baseCase == nullptr)
                return TResult {};
            else
                return baseCase(expr);
        return it->second(expr);
    }

    template <typename T>
    Visitor& on(TResult (*delegate)(T*)) {
        delegates.insert_or_assign(typeid(T), [delegate](AbstractExpression* expr) {
            return delegate(dynamic_cast<T*>(expr));
        });
        return *this;
    }

    Visitor& otherwise(TResult (*delegate)(AbstractExpression*)) {
        baseCase = delegate;
        return *this;
    }
};


template <typename TValue>
class Expression {
    std::shared_ptr<AbstractExpression> body;

public:
    using value_type = TValue;

    Expression() : body {} {}
    Expression(std::shared_ptr<AbstractExpression> body) : body(body) {}
    // template <typename TWrongType>
    // Expression(const TWrongType& other) {
    //     static_assert(false, "cannot convert from TWrongType to TValue");
    // }
    template <typename T>
    Expression(std::shared_ptr<T> other) : body(other) {
        static_assert(
            std::is_convertible_v<typename T::value_type, TValue>,
            "cannot convert from T::value_type to TValue");
    }
    Expression(const Expression<TValue>& other) : body(other.body) {}
};

template <typename TExpr, typename... Args>
inline auto make_expr(Args&&... args) {
    using TValue = typename TExpr::value_type;
    return Expression<TValue>(std::make_shared<TExpr>(std::forward<Args>(args)...));
}

class FloatConst : public AbstractExpression {
    float x;
public:
    using value_type = Float;
    FloatConst(float x) : x(x) {}
};

class Vec3Const : public AbstractExpression {
    float x, y, z;
public:
    using value_type = Vec3;
    Vec3Const(float x, float y, float z) : x(x), y(y), z(z) {}
};

class MakeVec4 : public AbstractExpression {
    Expression<Float> x, y, z, w;
public:
    using value_type = Vec4;
    using E = const Expression<Float>&;
    MakeVec4(E x, E y, E z, E w) : x(x), y(y), z(z), w(w) {}
};

class Vec3FromFloat : public AbstractExpression {
    Expression<Float> expr;
public:
    using value_type = Vec3;
    Vec3FromFloat(const Expression<Float>& expr) : expr(expr) {}
};

template <typename TVec>
class VecComponent : public AbstractExpression {
    Expression<TVec> vec;
    int index;
public:
    using value_type = Float;
    VecComponent(const Expression<TVec>& vec, int index) : vec(vec), index(index) {}
};

enum BuiltinIds : int {
    GL_POSITION = 0,
    GL_FRAGDEPTH = 1,
};

struct Location {
    std::string name;
    int glTypeId;
};

class Statement : public AbstractExpression {
protected:
    Statement() {}
public:
    virtual ~Statement() {}
};

template <typename TValue>
class LocationAssignment : public Statement {
    int location;
    Expression<TValue> value;
public:
    LocationAssignment(int location, const Expression<TValue>& value) : location(location), value(value) {}
    virtual ~LocationAssignment() {}
};

template <typename TValue>
class InputReference : public AbstractExpression {
    int glTypeId;
    int location;
public:
    using value_type = TValue;

    InputReference(int glTypeId, int location): glTypeId(glTypeId), location(location) {}
};

template <typename TValue>
class OutputReference : public AbstractExpression {
    int glTypeId;
    int location;

public:
    using value_type = TValue;

    OutputReference(int glTypeId, int location) : glTypeId(glTypeId), location(location) {}
};

template <typename TValue>
class BuiltinAssignment : public Statement {
    int location;
    Expression<TValue> value;
public:
    BuiltinAssignment(int location, const Expression<TValue>& value) : location(location), value(value) {}
    virtual ~BuiltinAssignment() {}
};

template <typename TValue>
class BuiltinReference : public AbstractExpression {
    int glBuiltinId;
public:
    using value_type = TValue;

    BuiltinReference(int glBuiltinId) : glBuiltinId(glBuiltinId) {}
};

template <typename TVec>
class DotExpr : public AbstractExpression {
    Expression<TVec> a, b;
public:
    using value_type = Float;

    DotExpr(const Expression<TVec>& a, const Expression<TVec>& b): a(a), b(b) {}
};

template <typename T>
class MulExpr : public AbstractExpression {
    Expression<T> a, b;
public:
    using value_type = T;

    MulExpr(const Expression<T>& a, const Expression<T>& b) : a(a), b(b) {}
};

inline Expression<Vec3> domul(const Expression<Float>& a, const Expression<Vec3>& b) {
    auto p = make_expr<Vec3FromFloat>(a);
    return make_expr<MulExpr<Vec3>>(p, b);
}

template <typename T>
class AddExpr : public AbstractExpression {
    Expression<T> a, b;

   public:
    using value_type = T;

    AddExpr(const Expression<T>& a, const Expression<T>& b) : a(a), b(b) {}
};

template <typename T>
inline auto doadd(const Expression<T>& a, const Expression<T>& b) {
    return make_expr<AddExpr<T>>(a, b);
}

class FunctionDef {
    std::string fn_name;
    std::vector<Statement*> statements;
public:
    FunctionDef(std::string_view name): fn_name(name) {
    }

    ~FunctionDef() {
        for (auto p : statements)
            delete p;
        statements.clear();
    }

    const std::string& name() const { return fn_name; }

    template <typename S, typename... Args>
    void addStatement(Args&&... args) {
        statements.push_back(new S(std::forward<Args>(args)...));
    }
};

typedef std::shared_ptr<FunctionDef> FunctionDefPtr;

}  // namespace ast

struct Float {
    ast::Expression<Float> value;
    static constexpr int glTypeId() { return 0; }
};

struct Vec2 {
    static constexpr int glTypeId() { return 1; }
};

struct Vec3 {
    using value_type = Vec3;
    ast::Expression<Vec3> value;
    static constexpr int glTypeId() { return 2; }
    Vec3(float x, float y, float z) {
        value = ast::make_expr<ast::Vec3Const>(x, y, z);
    }
    Vec3(const ast::Expression<Vec3>& value) : value(value) {}
    operator const ast::Expression<Vec3>& () { return value; }
    const ast::Expression<Vec3>& operator = (const ast::Expression<Vec3>& assignment) { return value = assignment; }
};

struct Vec4 {
    using value_type = Vec4;
    ast::Expression<Vec4> value;
    static constexpr int glTypeId() { return 3; }
    Vec4(const ast::Expression<Vec3>& xyz, float w) {
        value = ast::make_expr<ast::MakeVec4>(
            ast::make_expr<ast::VecComponent<Vec3>>(xyz, 0),
            ast::make_expr<ast::VecComponent<Vec3>>(xyz, 1),
            ast::make_expr<ast::VecComponent<Vec3>>(xyz, 2), 
            ast::make_expr<ast::FloatConst>(w)
        );
    }
    Vec4(const ast::Expression<Vec4>& value) : value(value) {}
    operator const ast::Expression<Vec4>& () { return value; }
    const ast::Expression<Vec4>& operator = (const ast::Expression<Vec4>& assignment) { return value = assignment; }
};

class ShaderBase {
    static thread_local ShaderBase* cur;
protected:
    std::vector<ast::Location> inputs;
    std::vector<ast::Location> outputs;
    std::map<std::string, ast::FunctionDefPtr> funcs;
    std::stack<ast::FunctionDefPtr> fnstack;
public:
    ShaderBase() {
        cur = this;
        auto main = std::make_shared<ast::FunctionDef>("main");
        fnstack.push(main);
        funcs.insert_or_assign(main->name(), main);
    }
    static ShaderBase* current() { return cur; }
    virtual void main() = 0;
    template <typename T>
    int registerInput(std::string_view name) {
        int slot = inputs.size();
        inputs.push_back(ast::Location { std::string(name), T::glTypeId() });
        return slot;
    }
    template <typename T>
    int registerOutput(std::string_view name) {
        int slot = outputs.size();
        outputs.push_back(ast::Location { std::string(name), T::glTypeId() });
        return slot;
    }
    template <typename S, typename... Args>
    void addStatement(Args&&... args) {
        fnstack.top()->addStatement<S>(std::forward<Args>(args)...);
    }
    template <typename A, typename B>
    ast::Expression<Float> dot(A a, B b) {
        static_assert(std::is_same_v<typename A::value_type, typename B::value_type>, "must dot vectors of same type");
        using TValue = typename A::value_type;
        auto v1 = ast::Expression<TValue>(a);
        auto v2 = ast::Expression<TValue>(b);
        return ast::make_expr<ast::DotExpr<TValue>>(v1, v2);
    }
};

template <typename A, typename B>
inline auto operator * (A a, B b) {
    using TA = typename A::value_type;
    using TB = typename B::value_type;
    return ast::domul(ast::Expression<TA>(a), ast::Expression<TB>(b));
}

template <typename A, typename B>
inline auto operator + (A a, B b) {
    using TA = typename A::value_type;
    using TB = typename B::value_type;
    return ast::doadd(ast::Expression<TA>(a), ast::Expression<TB>(b));
}

template<typename T>
class Output {
    ShaderBase* shader;
    int slot;
public:
    using value_type = T;

    Output(const char* name = 0) {
        shader = ShaderBase::current();
        slot = shader->registerOutput<T>(name);
    }

    template <typename TArg>
    ast::Expression<T> operator=(TArg arg) {
        auto expr = ast::Expression<T>(arg);
        shader->addStatement<ast::LocationAssignment<T>>(slot, expr);
        return *this;
    }

    operator ast::Expression<T>() {
        return ast::make_expr<ast::OutputReference<T>>(T::glTypeId(), slot);
    }
};

template<typename T>
class Input {
    ShaderBase* shader;
    int slot;
public:
    using value_type = T;

    Input(const char* name = 0) {
        shader = ShaderBase::current();
        slot = shader->registerInput<T>(name);
    }

    template <typename TArg>
    ast::Expression<T> operator = (TArg arg) {
        static_assert(false, "cannot assign to shader inputs");
        // auto expr = ast::Expression<T>(arg);
        // shader->addStatement<ast::LocationAssignment<T>>(slot, expr);
        // return *this;
    }

    operator ast::Expression<T> () {
        return ast::make_expr<ast::InputReference<T>>(T::glTypeId(), slot);
    }
};

template<typename T>
class Builtin {
    ShaderBase* shader;
    int glBuiltinId;
public:
    Builtin(int glBuiltinId) : glBuiltinId(glBuiltinId) {
        shader = ShaderBase::current();
    }

    template <typename TArg>
    ast::Expression<T> operator = (TArg arg) {
        auto expr = ast::Expression<T>(arg);
        shader->addStatement<ast::BuiltinAssignment<T>>(glBuiltinId, expr);
        return *this;
    }

    operator ast::Expression<T> () {
        return ast::make_expr<ast::BuiltinReference<T>>(glBuiltinId);
    }
};

class VertexShader : public ShaderBase {
public:
    Builtin<Vec3> gl_Position { ast::GL_POSITION };
};

class FragmentShader : public ShaderBase {
public:
    Builtin<Float> gl_FragDepth { ast::GL_FRAGDEPTH };

    Shader compile();
};

}
}

#endif // INC_HOTFISH_SHADERS_HPP
