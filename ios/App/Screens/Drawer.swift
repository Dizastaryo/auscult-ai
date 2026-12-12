import AuscultKit
import SwiftUI

/// The menu from the left, as in familiar AI apps: search, a new check, the history by day with the verdict's colour, the profile at the bottom.
struct DrawerView: View {
    @Environment(AppModel.self) private var app
    @Environment(Router.self) private var router
    @State private var askOut = false
    @GestureState private var drag: CGFloat = 0

    var body: some View {
        @Bindable var history = app.history
        GeometryReader { g in
            let width = min(g.size.width * 0.84, 380)
            ZStack(alignment: .leading) {
                Palette.ink.opacity(router.drawer ? 0.28 : 0).ignoresSafeArea()
                    .onTapGesture { close() }
                VStack(alignment: .leading, spacing: 0) {
                    HStack(spacing: 8) {
                        Image(systemName: "magnifyingglass").foregroundStyle(Palette.ink3)
                        TextField("Поиск по проверкам", text: $history.query).font(Typo.sans(15))
                    }
                    .padding(.horizontal, 14).frame(height: 44)
                    .background(Palette.paper2, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .padding(.top, 8)

                    Button { Task { await app.chat.startNew() }; close() } label: {
                        HStack(spacing: 12) {
                            Image(systemName: "plus").font(.system(size: 16, weight: .bold)).foregroundStyle(.white)
                                .frame(width: 32, height: 32).background(Palette.brand, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                            Text("Новая проверка").font(Typo.sans(16, .semibold)).foregroundStyle(Palette.ink)
                            Spacer()
                        }
                        .padding(.horizontal, 12).padding(.vertical, 12).contentShape(Rectangle())
                    }
                    .padding(.top, 8)

                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 2) {
                            let groups = history.groups()
                            if groups.isEmpty {
                                Text(history.query.isEmpty ? "Здесь появятся ваши проверки" : "Ничего не нашлось")
                                    .font(Typo.small).foregroundStyle(Palette.ink3).padding(12)
                            }
                            ForEach(groups) { group in
                                Text(group.title).font(Typo.sans(12, .medium, relativeTo: .caption)).foregroundStyle(Palette.ink3)
                                    .padding(.horizontal, 12).padding(.top, 16).padding(.bottom, 6)
                                ForEach(group.chats) { c in
                                    HistoryRow(chat: c, current: c.id == app.chat.chatId) {
                                        Task { await app.chat.open(c.id) }
                                        close()
                                    }
                                    .contextMenu {
                                        Button("Удалить", systemImage: "trash", role: .destructive) {
                                            Task {
                                                await history.delete(c.id)
                                                if c.id == app.chat.chatId { await app.chat.startNew() }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    .scrollIndicators(.hidden)
                    .padding(.top, 4)

                    Button { close(); router.howTo = true } label: {
                        HStack(spacing: 12) {
                            Image(systemName: "stethoscope").font(.system(size: 15, weight: .semibold)).foregroundStyle(Palette.brand)
                                .frame(width: 32, height: 32).background(Palette.brandSoft, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                            Text("Как записать сердце").font(Typo.sans(15, .medium)).foregroundStyle(Palette.ink)
                            Spacer()
                        }
                        .padding(.horizontal, 12).padding(.vertical, 8).contentShape(Rectangle())
                    }
                    .padding(.top, 4)

                    HStack(spacing: 8) {
                        Button { router.path.append(.about); close() } label: { Label("О системе", systemImage: "info.circle") }
                            .buttonStyle(GhostButton())
                        Button(role: .destructive) { askOut = true } label: { Label("Выйти", systemImage: "rectangle.portrait.and.arrow.right") }
                            .buttonStyle(GhostButton()).foregroundStyle(Palette.urgent)
                    }
                    .padding(.vertical, 12)

                    Button { router.path.append(.profile); close() } label: {
                        HStack(spacing: 12) {
                            Avatar(name: app.profile.displayName, size: 40)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(app.profile.displayName).font(Typo.sans(16, .medium)).foregroundStyle(Palette.ink)
                                Text(Texts.maskedPhone(app.user?.phone ?? app.profile.user?.phone ?? "")).font(Typo.mono(12)).foregroundStyle(Palette.ink3)
                            }
                            Spacer()
                            Image(systemName: "chevron.right").foregroundStyle(Palette.ink3)
                        }
                        .padding(.horizontal, 12).padding(.vertical, 16).contentShape(Rectangle())
                    }
                    .overlay(alignment: .top) { Divider1().padding(.horizontal, -16) }
                }
                .padding(.horizontal, 16)
                .frame(width: width)
                .background(Palette.paper.ignoresSafeArea())
                .shadow(color: Palette.ink.opacity(0.2), radius: 30, x: 20)
                .offset(x: router.drawer ? min(0, drag) : -width - 40)
                .gesture(DragGesture().updating($drag) { v, s, _ in s = v.translation.width }
                    .onEnded { v in if v.translation.width < -80 { close() } })
            }
            .animation(.spring(duration: 0.35), value: router.drawer)
        }
        .task(id: router.drawer) { if router.drawer { await app.history.refresh() } }
        .confirmationDialog("Выйти из аккаунта?", isPresented: $askOut, titleVisibility: .visible) {
            Button("Выйти", role: .destructive) { close(); Task { await app.signOut() } }
        } message: {
            Text("Проверки останутся на сервере. Войти снова можно через WhatsApp.")
        }
    }

    private func close() { router.drawer = false }
}

private struct HistoryRow: View {
    let chat: ChatSummary
    let current: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 12) {
                Circle().fill(chat.verdict.map { Palette.tone(Texts.tone($0)) } ?? Palette.ink4).frame(width: 8, height: 8)
                VStack(alignment: .leading, spacing: 1) {
                    Text(chat.title).font(Typo.sans(15)).foregroundStyle(Palette.ink).lineLimit(1)
                    Text(HistoryModel.subtitle(chat)).font(Typo.sans(12)).foregroundStyle(Palette.ink3).lineLimit(1)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 12).padding(.vertical, 10)
            .background(current ? Palette.card : .clear, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(current ? Palette.line : .clear))
            .contentShape(Rectangle())
        }
        .accessibilityLabel("\(chat.title), \(Texts.historyLabel(chat.verdict))")
    }
}
