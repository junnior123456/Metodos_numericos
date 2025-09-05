import streamlit as st
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

st.title("Métodos de Raíces: Newton, Bisección y Punto Fijo")

# Entradas comunes
fx_str = st.text_input("f(x) =", "1 - x**2 - atan(x)")
metodo = st.selectbox("Método", ["Newton-Raphson", "Bisección", "Punto Fijo"])
tol_perc = st.number_input("Tolerancia Ea (%)", value=1.0, step=0.1)
max_iter = st.number_input("Iteraciones máximas", value=50, step=1)

# Campos por método
col1, col2 = st.columns(2)
with col1:
    if metodo == "Newton-Raphson":
        x0 = st.number_input("x0 (Newton)", value=0.5)
    elif metodo == "Bisección":
        a = st.number_input("a (Bisección)", value=0.0)
with col2:
    if metodo == "Bisección":
        b = st.number_input("b (Bisección)", value=1.0)
    elif metodo == "Punto Fijo":
        x0_pf = st.number_input("x0 (Punto Fijo)", value=0.5)

gx_str = None
if metodo == "Punto Fijo":
    gx_str = st.text_input("g(x) para Punto Fijo:", "sqrt(1 - atan(x))")

# Preparar funciones con SymPy
x = sp.symbols('x')
locals_map = {"atan": sp.atan, "sqrt": sp.sqrt}
f_expr = sp.sympify(fx_str, locals=locals_map)
f = sp.lambdify(x, f_expr, 'numpy')

def deriv_num(g, xval):
    h = 1e-6
    return (g(xval+h) - g(xval-h)) / (2*h)

rows = []
raiz = None

if st.button("Calcular"):
    try:
        if metodo == "Newton-Raphson":
            xn = float(x0)
            for i in range(1, int(max_iter)+1):
                fx = float(f(xn))
                dfx = float(deriv_num(f, xn))
                if not np.isfinite(fx) or not np.isfinite(dfx):
                    st.error(f"Valor no finito en i={i}."); break
                if abs(dfx) < 1e-12:
                    st.error(f"Derivada ~0 en i={i}."); break
                xnext = xn - fx/dfx
                ea = np.nan if i==1 else abs((xnext-xn)/xnext)*100.0
                rows.append([i, xnext, float(f(xnext)), ea])
                xn = xnext
                if i>1 and ea < tol_perc: break
            raiz = rows[-1][1] if rows else None

        elif metodo == "Bisección":
            a_ = float(a); b_ = float(b)
            if a_ >= b_:
                st.error("Se requiere a < b."); st.stop()
            if float(f(a_))*float(f(b_)) > 0:
                st.error("f(a) y f(b) deben tener signos opuestos."); st.stop()
            cold = np.nan
            for i in range(1, int(max_iter)+1):
                c = 0.5*(a_+b_); fc = float(f(c))
                ea = np.nan if np.isnan(cold) else abs((c-cold)/c)*100.0
                rows.append([i, c, fc, ea])
                if not np.isnan(ea) and ea < tol_perc:
                    raiz = c; break
                if float(f(a_))*fc < 0: b_ = c
                else: a_ = c
                cold = c
            if raiz is None: raiz = c

        elif metodo == "Punto Fijo":
            g_expr = sp.sympify(gx_str, locals=locals_map)
            g = sp.lambdify(x, g_expr, 'numpy')
            xn = float(x0_pf)
            xold = np.nan
            for i in range(1, int(max_iter)+1):
                xnext = float(g(xn))
                ea = np.nan if np.isnan(xold) else abs((xnext-xold)/xnext)*100.0
                rows.append([i, xnext, float(f(xnext)), ea])
                xn = xnext; xold = xnext
                if i>1 and ea < tol_perc: break
            raiz = rows[-1][1] if rows else None

        # Mostrar tabla
        if rows:
            st.subheader("Iteraciones")
            st.table([{
                "i": r[0],
                "x_i": f"{r[1]:.10f}",
                "f(x_i)": f"{r[2]:.3e}",
                "Ea (%)": "—" if (np.isnan(r[3]) if isinstance(r[3], float) else False) else f"{r[3]:.4f}"
            } for r in rows])

            st.success(f"Método: {metodo} | Raíz ≈ {raiz:.10f} | Iteraciones: {len(rows)}")

            # Gráfico
            xs = np.linspace(raiz-2, raiz+2, 600)
            ys = f(xs)
            fig, ax = plt.subplots()
            ax.axhline(0)
            ax.plot(xs, ys, label=f"f(x) = {fx_str}")
            ax.plot([raiz],[f(raiz)],'ro',label=f"Raíz ≈ {raiz:.6f}")
            ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.legend(); ax.grid(True, alpha=.3)
            st.pyplot(fig)
        else:
            st.warning("No se generaron iteraciones.")

    except Exception as e:
        st.error(f"Ocurrió un error: {e}")
